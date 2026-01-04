import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from typing import List, Dict, Any

# 缺陷类型定义
DEFECT_TYPES = [
    "逻辑死循环",
    "条件缺失", 
    "答案错误",
    "考察知识点不准确",
    "素养不一致",
    "情境和问题不相关"
]

class DataSynthesizer:
    def __init__(self):
        self.output_dir = "data/train_critic"
        self.llm_client = self._init_llm_client()
        
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
    
    def _init_llm_client(self):
        """初始化LLM客户端"""
        from llm import llm_service
        return llm_service
    
    def get_processed_ids(self, output_file: str) -> set:
        """获取已处理的题目ID，用于断点重续"""
        processed_ids = set()
        if os.path.exists(output_file):
            try:
                with open(output_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            result = json.loads(line.strip())
                            processed_ids.add(result.get('question_id', ''))
                print(f"从 {output_file} 中读取到 {len(processed_ids)} 条已处理记录")
            except Exception as e:
                print(f"读取已处理记录失败: {e}")
        return processed_ids
    
    def generate_synthesis_prompt(self, question_data: Dict[str, Any]) -> str:
        """生成合成正确判断的提示词"""
        question_info = question_data.get('question_info', {})
        true_label = question_data.get('true_label')
        
        # 根据真实标签确定正确的判断方向
        if true_label == 1:
            correct_direction = "这是一道真题，请给出正确的判断过程和理由"
        else:
            correct_direction = "这不是一道真题，请给出正确的判断过程和理由，并指出其缺陷"
        
        prompt = f"""
请基于以下数学题目的真实标签（{true_label}，1为真题，0为非真题），给出正确的判断过程和理由：

题目信息：
- 年级：{question_info.get('grade', '')}
- 难度：{question_info.get('difficulty', '')}
- 知识点：{', '.join(question_info.get('knowledge', []))}
- 素养：{', '.join(question_info.get('competence', []))}
- 题型：{question_info.get('type', '')}
- 题干：{question_info.get('content', '')}
- 答案：{question_info.get('answer', '')}
- 解析：{question_info.get('analysis', '')}

真实标签：{true_label} ({'真题' if true_label == 1 else '非真题'})

{correct_direction}

请按照以下要求进行分析：

第一块：判断过程和理据（请分开返回5个维度的分析）
1. 逻辑严密性：尝试推演答案，检查是否存在条件缺失、已知条件冲突或答案错误
2. 情境契合度：判定情境是否是"外挂"的（删了情境也能做题）还是"内嵌"的（必须理解情境才能建模）
3. 知识点适配度：考察的知识点是否与题目实际考查的内容高度一致，是否有偏移
4. 素养适配度：评价题目任务是否达到了标注的competence级别
5. 年级适配度：所出的题目是否适合当前年级的学生

第二块：判断结果
1. 真题的概率：1-100分，100分为一定是真题（请根据真实标签给出正确的概率）
2. 标签：{true_label}（必须与真实标签一致）
3. 缺陷类型（如果真实标签为0，请从以下选项中选择一个合适的缺陷类型）：
   {', '.join(DEFECT_TYPES)}

请以JSON格式返回，包含以下字段：
- logic_rigor: 逻辑严密性分析
- context_fit: 情境契合度分析  
- knowledge_alignment: 知识点适配度分析
- competence_alignment: 素养适配度分析
- grade_suitability: 年级适配度分析
- real_probability: 真题概率（1-100，请根据真实标签给出正确的概率）
- predicted_label: 预测标签，必须为 {true_label}
- defect_type: 缺陷类型（如果真实标签为0，则必须选择一个缺陷类型）

请确保分析详细、客观，并基于数学教育的基本原则进行评估，同时确保预测标签与真实标签一致。
"""
        return prompt
    
    def call_llm(self, prompt: str, max_retries: int = 3) -> Dict[str, Any]:
        """调用LLM进行合成"""
        for attempt in range(max_retries):
            try:
                response = self.llm_client.chat(prompt, temperature=0.3)
                
                # 尝试解析JSON响应
                if response.startswith('```json'):
                    response = response.replace('```json', '').replace('```', '').strip()
                
                # 清理响应中的非法控制字符
                import re
                response = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', response)
                
                result = json.loads(response, strict=False)
                
                # 验证必要字段
                required_fields = [
                    'logic_rigor', 'context_fit', 'knowledge_alignment', 
                    'competence_alignment', 'grade_suitability',
                    'real_probability', 'predicted_label'
                ]
                for field in required_fields:
                    if field not in result:
                        raise ValueError(f"缺少必要字段: {field}")
                
                # 如果真实标签为0，必须包含缺陷类型
                if result['predicted_label'] == 0 and 'defect_type' not in result:
                    raise ValueError("预测标签为0时必须包含缺陷类型")
                
                return result
                
            except Exception as e:
                print(f"第 {attempt + 1} 次调用失败: {e}")
                if attempt == max_retries - 1:
                    # 返回默认结果
                    return {
                        'logic_rigor': '合成过程中出现错误',
                        'context_fit': '合成过程中出现错误',
                        'knowledge_alignment': '合成过程中出现错误',
                        'competence_alignment': '合成过程中出现错误',
                        'grade_suitability': '合成过程中出现错误',
                        'real_probability': 50,
                        'predicted_label': 0,
                        'defect_type': '答案错误'
                    }
    
    def synthesize_data_batch(self, questions: List[Dict[str, Any]], 
                             output_file: str,
                             max_workers: int = 5) -> int:
        """批量合成数据"""
        processed_ids = self.get_processed_ids(output_file)
        questions_to_process = []
        
        # 过滤已处理的题目
        for question in questions:
            question_id = question.get('question_id', '')
            if question_id not in processed_ids:
                questions_to_process.append(question)
        
        if not questions_to_process:
            print(f"所有题目已合成完成，共 {len(processed_ids)} 条记录")
            return 0
        
        print(f"需要合成 {len(questions_to_process)} 条题目")
        
        successful_count = 0
        lock = threading.Lock()
        results = []
        
        def process_single_question(question, pbar):
            nonlocal successful_count, results
            try:
                prompt = self.generate_synthesis_prompt(question)
                synthesis_result = self.call_llm(prompt)
                
                # 构建完整的结果记录
                complete_result = {
                    'question_id': question.get('question_id', ''),
                    'model_name': 'gemini-3-flash-preview',
                    'true_label': question.get('true_label', 0),
                    'question_info': question.get('question_info', {}),
                    'synthesis_result': synthesis_result,
                    'original_evaluation': question.get('evaluation_result', {})
                }
                
                # 追加写入文件
                with lock:
                    with open(output_file, 'a', encoding='utf-8') as f:
                        f.write(json.dumps(complete_result, ensure_ascii=False) + '\n')
                    results.append(complete_result)
                    successful_count += 1
                    pbar.set_description("合成题目")
                    pbar.set_postfix(成功数=successful_count)
                
                return True
            except Exception as e:
                print(f"处理题目失败: {e}")
                return False
        
        # 使用线程池并行处理
        with tqdm(total=len(questions_to_process), desc="合成题目") as pbar:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # 一次性提交所有任务
                futures = {executor.submit(process_single_question, question, pbar): question 
                          for question in questions_to_process}
                
                # 按完成顺序处理结果
                for future in as_completed(futures):
                    if future.result():
                        pbar.update(1)
        
        return successful_count
    
    def run_synthesis(self, max_workers: int = 3):
        """运行合成流程"""
        print("开始合成正确的判断推理过程...")
        
        # 加载错误预测的数据
        neg_file = os.path.join(self.output_dir, "gemini-3-flash-preview_evaluations_neg.jsonl")
        if not os.path.exists(neg_file):
            print(f"错误预测数据文件不存在: {neg_file}")
            print("请先运行 data_filter.py 生成负样本数据")
            return
        
        incorrect_data = []
        try:
            with open(neg_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        incorrect_data.append(json.loads(line.strip()))
            print(f"成功加载 {len(incorrect_data)} 条错误预测数据")
        except Exception as e:
            print(f"加载错误预测数据失败: {e}")
            return
        
        # 设置输出文件
        output_file = os.path.join(self.output_dir, "gemini-3-flash-preview_evaluations_synthetic.jsonl")
        
        # 批量合成数据
        successful_count = self.synthesize_data_batch(incorrect_data, output_file, max_workers)
        
        print(f"合成完成，成功合成 {successful_count} 条题目")
        print(f"合成结果已保存到: {output_file}")

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="数据合成器")
    parser.add_argument("--workers", type=int, default=6,
                       help="并发工作线程数")
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("数据合成器启动")
    print("=" * 50)
    
    synthesizer = DataSynthesizer()
    synthesizer.run_synthesis(max_workers=args.workers)
    
    print("=" * 50)
    print("数据合成任务完成")
    print("=" * 50)

if __name__ == "__main__":
    main()
