import json
import os
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from typing import List, Dict, Any
import uuid
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
import numpy as np

# 缺陷类型定义
DEFECT_TYPES = [
    "逻辑死循环",
    "条件缺失", 
    "答案错误",
    "考察知识点不准确",
    "素养不一致",
    "情境和问题不相关"
]

class QuestionCritic:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.output_dir = "data/critic"
        self.data_dir = "data"
        
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 根据模型名称初始化对应的LLM客户端
        self.llm_client = self._init_llm_client(model_name)
    
    def _init_llm_client(self, model_name: str):
        """初始化LLM客户端"""
        # 这里需要根据不同的模型初始化不同的客户端
        # 目前先使用现有的llm_service，后续需要扩展支持其他模型
        from llm import llm_service
        return llm_service
    
    def load_questions(self, file_type: str) -> List[Dict[str, Any]]:
        """加载题目数据"""
        if file_type == "real":
            file_path = os.path.join(self.data_dir, "items.jsonl")
            label = 1  # 真题标签为1
        elif file_type == "high_quality":
            file_path = os.path.join(self.data_dir, "items_pos.jsonl")
            label = 0  # 非真题标签为0
        elif file_type == "low_quality":
            file_path = os.path.join(self.data_dir, "items_neg.jsonl")
            label = 0  # 非真题标签为0
        else:
            raise ValueError(f"不支持的文件类型: {file_type}")
        
        questions = []
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        question = json.loads(line.strip())
                        # 添加标签信息
                        question['true_label'] = label
                        questions.append(question)
            print(f"成功加载 {len(questions)} 条{file_type}题目数据")
            return questions
        except Exception as e:
            print(f"加载题目数据失败: {e}")
            return []
    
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
    
    def generate_critic_prompt(self, question: Dict[str, Any]) -> str:
        """生成评估题目的提示词"""
        prompt = f"""
请评估以下数学题目的质量，并给出详细的判断过程和结果：

题目信息：
- 年级：{question.get('grade', '')}
- 难度：{question.get('difficulty', '')}
- 知识点：{', '.join(question.get('knowledge', []))}
- 素养：{', '.join(question.get('competence', []))}
- 题型：{question.get('type', '')}
- 题干：{question.get('content', '')}
- 答案：{question.get('answer', '')}
- 解析：{question.get('analysis', '')}

请按照以下要求进行评估：

第一块：判断过程和理据（请分开返回5个维度的分析）
1. 逻辑严密性：尝试推演答案，检查是否存在条件缺失、已知条件冲突或答案错误
2. 情境契合度：判定情境是否是"外挂"的（删了情境也能做题）还是"内嵌"的（必须理解情境才能建模）
3. 知识点适配度：考察的知识点是否与题目实际考查的内容高度一致，是否有偏移
4. 素养适配度：评价题目任务是否达到了标注的competence级别
5. 年级适配度：所出的题目是否适合当前年级的学生

第二块：判断结果
1. 真题的概率：1-100分，100分为一定是真题
2. 标签：0/1，1为真题，0为非真题
3. 缺陷类型（如果认为不是真题，请从以下选项中选择一个）：
   {', '.join(DEFECT_TYPES)}

请以JSON格式返回，包含以下字段：
- logic_rigor: 逻辑严密性分析
- context_fit: 情境契合度分析  
- knowledge_alignment: 知识点适配度分析
- competence_alignment: 素养适配度分析
- grade_suitability: 年级适配度分析
- real_probability: 真题概率（1-100）
- predicted_label: 预测标签，认为是真题，请返回1（0或1）
- defect_type: 缺陷类型（如果predicted_label为0，则必须选择一个缺陷类型）

请确保分析详细、客观，并基于数学教育的基本原则进行评估。
"""
        return prompt
    
    def call_llm(self, prompt: str, max_retries: int = 3) -> Dict[str, Any]:
        """调用LLM进行评估"""
        for attempt in range(max_retries):
            try:
                response = self.llm_client.chat(prompt, temperature=0.3)  # 使用较低的温度以获得更一致的评估
                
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
                
                # 如果预测标签为0，必须包含缺陷类型
                if result['predicted_label'] == 0 and 'defect_type' not in result:
                    raise ValueError("预测标签为0时必须包含缺陷类型")
                
                return result
                
            except Exception as e:
                print(f"第 {attempt + 1} 次调用失败: {e}")
                if attempt == max_retries - 1:
                    # 返回默认结果
                    return {
                        'logic_rigor': '评估过程中出现错误',
                        'context_fit': '评估过程中出现错误',
                        'knowledge_alignment': '评估过程中出现错误',
                        'competence_alignment': '评估过程中出现错误',
                        'grade_suitability': '评估过程中出现错误',
                        'real_probability': 50,
                        'predicted_label': 0,
                        'defect_type': '答案错误'
                    }
    
    def evaluate_questions_batch(self, questions: List[Dict[str, Any]], 
                                output_file: str,
                                max_workers: int = 5) -> int:
        """批量评估题目"""
        processed_ids = self.get_processed_ids(output_file)
        questions_to_process = []
        
        # 过滤已处理的题目
        for question in questions:
            question_id = question.get('que_id', '')
            if question_id not in processed_ids:
                questions_to_process.append(question)
        
        if not questions_to_process:
            print(f"所有题目已评估完成，共 {len(processed_ids)} 条记录")
            return 0
        
        print(f"需要评估 {len(questions_to_process)} 条题目")
        
        successful_count = 0
        lock = threading.Lock()
        results = []
        
        def process_single_question(question, pbar):
            nonlocal successful_count, results
            try:
                prompt = self.generate_critic_prompt(question)
                evaluation_result = self.call_llm(prompt)
                
                # 构建完整的结果记录
                complete_result = {
                    'question_id': question.get('que_id', ''),
                    'model_name': self.model_name,
                    'true_label': question.get('true_label', 0),
                    'question_info': {
                        'grade': question.get('grade', ''),
                        'difficulty': question.get('difficulty', ''),
                        'knowledge': question.get('knowledge', []),
                        'competence': question.get('competence', []),
                        'type': question.get('type', ''),
                        'content': question.get('content', ''),
                        'answer': question.get('answer', ''),
                        'analysis': question.get('analysis', ''),
                        'quality_type': question.get('quality_type', 'unknown'),  # 添加quality_type字段
                        'question_type': question.get('question_type', 'unknown')  # 添加question_type字段
                    },
                    'evaluation_result': evaluation_result
                }
                
                # 追加写入文件
                with lock:
                    with open(output_file, 'a', encoding='utf-8') as f:
                        f.write(json.dumps(complete_result, ensure_ascii=False) + '\n')
                    results.append(complete_result)
                    successful_count += 1
                    pbar.set_description(f"{self.model_name}评估题目")
                    pbar.set_postfix(成功数=successful_count)
                
                return True
            except Exception as e:
                print(f"处理题目失败: {e}")
                return False
        
        # 使用线程池并行处理
        with tqdm(total=len(questions_to_process), desc=f"{self.model_name}评估题目") as pbar:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # 一次性提交所有任务
                futures = {executor.submit(process_single_question, question, pbar): question 
                          for question in questions_to_process}
                
                # 按完成顺序处理结果
                for future in as_completed(futures):
                    if future.result():
                        pbar.update(1)
        
        return successful_count, results
    
    def run_evaluation(self, max_workers: int = 3):
        """运行评估流程，只生成评估数据"""
        print(f"开始使用 {self.model_name} 评估题目...")
        
        # 加载所有题目数据
        real_questions = self.load_questions("real")
        high_quality_questions = self.load_questions("high_quality")
        low_quality_questions = self.load_questions("low_quality")
        
        # 为题目添加类型信息，用于后续分析
        for q in real_questions:
            q['question_type'] = 'real'
        for q in high_quality_questions:
            q['question_type'] = 'high_quality'
            # 确保quality_type字段存在
            if 'quality_type' not in q:
                q['quality_type'] = 'high'
        for q in low_quality_questions:
            q['question_type'] = 'low_quality'
            # 确保quality_type字段存在
            if 'quality_type' not in q:
                q['quality_type'] = 'low'
        
        # 合并所有题目
        all_questions = real_questions + high_quality_questions + low_quality_questions
        print(f"总共加载 {len(all_questions)} 条题目")
        
        # 设置输出文件
        output_file = os.path.join(self.output_dir, f"{self.model_name}_evaluations.jsonl")
        
        # 批量评估题目
        successful_count, results = self.evaluate_questions_batch(
            all_questions, output_file, max_workers
        )
        
        print(f"评估完成，成功评估 {successful_count} 条题目")
        print(f"评估结果已保存到: {output_file}")
        print("请使用 result_analyzer.py 进行结果分析")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="题目评估器")
    parser.add_argument("--model", type=str, default="gpt-4o",
                       help="选择要测试的模型")
    parser.add_argument("--workers", type=int, default=10,
                       help="并发工作线程数")
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("题目评估器启动")
    print(f"测试模型: {args.model}")
    print("=" * 50)
    
    critic = QuestionCritic(args.model)
    critic.run_evaluation(max_workers=args.workers)
    
    print("=" * 50)
    print("题目评估任务完成")
    print("=" * 50)

if __name__ == "__main__":
    main()
