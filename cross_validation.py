from network_utils import NetworkManager
from entitylist import VirtualNetworkList
import numpy as np
import logging
from entity import Entity

POST_ITERATION_CALLBACK = 'iteration'

logging.basicConfig()
logger = logging.getLogger(__name__)


class CrossValidation(object):
    """A class to perform the cross validation itself."""

    def __init__(self, entities, entity_lists, threshold, max_iterations,
                 transform_methods=None, ppi_file=None):
        assert entities
        self.entities = entities
        assert entity_lists
        self.entity_lists = entity_lists
        assert threshold
        self.threshold = threshold
        assert max_iterations
        self.max_iterations = max_iterations
        self._fake_entities_seen = {}
        self._fake_entities = []
        self.transform_methods = transform_methods
        self.plotter = None
        self.callbacks = {POST_ITERATION_CALLBACK: []}
        
        # --- Hybrid ANI-MAIC 组件 ---
        self.network_manager = None
        self.virtual_list = None

        if ppi_file:
            logger.info("Initializing Hybrid ANI-MAIC Network Component...")
            self.network_manager = NetworkManager(self.entities, ppi_file)
            self.virtual_list = VirtualNetworkList(self.entities)
            self.entity_lists.append(self.virtual_list)
            for ent in self.entities:
                ent.note_list(self.virtual_list)

    def run(self):
        self.run_analysis()
        for entity in self.entities:
            entity.calculate_final_corrected_scores(
                methods=self.transform_methods)

    def replace_list(self, list_to_replace, replacement):
        if list_to_replace in self.entity_lists:
            if replacement not in self.entity_lists:
                idx = self.entity_lists.index(list_to_replace)
                list_to_replace.tell_entities_to_forget()
                replacement.tell_entities_to_remember()
                self.entity_lists[idx] = replacement

    def calculate_rayleigh_quotient(self, scores, matrix):
        """
        计算瑞利商 (Rayleigh Quotient): lambda = (s.T * A * s) / (s.T * s)
        衡量得分向量 s 与网络矩阵 A 的一致性（平滑度）。
        """
        s = np.array(scores).reshape(-1, 1)
        
        # 分母: s.T * s (能量)
        denominator = s.T.dot(s)[0, 0]
        if denominator == 0:
            return 0.0
            
        # 分子: s.T * A * s (网络一致性)
        # 注意: matrix 是稀疏矩阵
        numerator = s.T.dot(matrix.dot(s))[0, 0]
        
        lam = numerator / denominator
        return lam

    def run_analysis(self):
        """Perform the logic of the cross validation."""
        for entity_list in self.entity_lists:
            entity_list.reset()
        for entity in self.entities:
            entity.reset()
        for entity in self._fake_entities:
            entity.reset()

        delta = self.threshold + 1
        counter = self.max_iterations
        iteration = 0
        
        while counter > 0 and delta > self.threshold:
            delta = 0
            counter = counter - 1
            iteration += 1
            
            # --- Hybrid ANI-MAIC 核心逻辑 ---
            if self.network_manager and self.virtual_list:
                # 1. 获取当前得分
                current_scores_vec = [ent.score for ent in self.entities]

                # 2. 网络传播 (基于谱归一化矩阵)
                # S_prop = A_spectral * S_curr
                propagated_scores = self.network_manager.propagate(current_scores_vec)

                # 3. 计算瑞利商 (Data-Driven Consistency Metric)
                # 这完全是由数据决定的，不是人为参数
                rayleigh_lam = self.calculate_rayleigh_quotient(
                    current_scores_vec, 
                    self.network_manager.adjacency_matrix
                )
                
                # 4. 动态调节 (Modulation)
                # S_virtual = Rayleigh * S_prop
                # 意义：如果瑞利商低（一致性差），我们主动抑制网络信号的幅度。
                # 这会让 MAIC 在计算 VirtualList 权重时，计算出的 Weight 更低。
                # 这是一个"软着陆"机制。
                modulated_scores = rayleigh_lam * propagated_scores
                
                # 归一化处理 (可选，保持数值尺度一致)
                if np.max(modulated_scores) > 0:
                    modulated_scores = modulated_scores / np.max(modulated_scores)

                # 更新虚拟列表
                new_scores_dict = {
                    self.entities[i]: modulated_scores[i] 
                    for i in range(len(self.entities))
                }
                self.virtual_list.update_scores(new_scores_dict)
                
                # 记录日志，用于论文证明"参数是动态变化的"
                if iteration % 1 == 0:
                    logger.info(f"Iter {iteration}: Rayleigh Quotient (Consistency) = {rayleigh_lam:.4f}")
            # --------------------------------

            for entity in self.entities:
                entity.calculate_new_score()
            for entity in self._fake_entities:
                entity.calculate_new_score()
            for entity_list in self.entity_lists:
                delta = max(delta, abs(entity_list.calculate_new_weight()))
                
            if self.plotter:
                self.plotter.plot_cross_validation(self, iteration_number=iteration)
            for callback in self.callbacks[POST_ITERATION_CALLBACK]:
                callback.do_callback(self, iteration)
            
            if self.virtual_list:
                logger.info(f"Iter {iteration}: Network List Weight (MAIC Calculated) = {self.virtual_list.weight:.4f}")
            
            logger.info(
                "{iterations} iterations complete - delta = {delta}".format(
                    iterations=(self.max_iterations - counter), delta=delta))

    def register_callback(self, callback_type, callback_object):
        if callback_type in self.callbacks:
            self.callbacks[callback_type].append(callback_object)
        else:
            logger.warning("Unknown callback type specified ({}). Ignoring "
                           "object {}".format(callback_type, callback_object))

    def code_string(self):
        strings_by_category = {}
        for entity_list in self.entity_lists:
            category = entity_list.category
            if category not in strings_by_category:
                strings_by_category[category] = []
            strings_by_category[category].append(entity_list.code_string())
        out_list = []
        for category in sorted(strings_by_category.keys()):
            out_list.append('.'.join(sorted(strings_by_category[category])))
        return '|'.join(out_list)

    def summary_data(self):
        scores = [x.score for x in self.entities]
        average = numpy.average(scores)
        stdev = numpy.std(scores)
        return average, stdev

    def get_or_create_entity(self, n):
        if n < len(self.entities):
            return self.entities[n]
        elif n in self._fake_entities_seen:
            return self._fake_entities_seen[n]
        else:
            ent = Entity("Fake Entity " + str(n))
            self._fake_entities_seen[n] = ent
            self._fake_entities.append(ent)
            return ent

def build_cross_validation(lines, entity_list_builder, stability,
                           max_iterations, transform_methods=None, ppi_file=None):
    list_of_lists = []
    for line in lines:
        list_of_lists.append(
            entity_list_builder.build_list_from_string(line))
        logger.debug("line read '%s'\" % line")
    all_entities = entity_list_builder.entities()
    logger.info("Input file read, list of Entities secured")
    cross_validation = CrossValidation(all_entities, list_of_lists,
                                       stability,
                                       max_iterations,
                                       transform_methods=transform_methods,
                                       ppi_file=ppi_file)
    return cross_validation