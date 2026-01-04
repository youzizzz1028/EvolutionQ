import json
import os
import threading
import time
import uuid
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from llm import llm_service
from typing import List, Dict, Any
from tqdm import tqdm

# 劣构问题类型定义
LOW_QUALITY_TYPES = [
    "逻辑死循环",
    "条件缺失", 
    "答案错误",
    "考察知识点不准确",
    "素养不一致",
    "情境和问题不相关"
]

class QuestionGenerator:
    def __init__(self):
        self.llm = llm_service
        self.output_dir = "data"
        
    def load_existing_questions(self) -> List[Dict[str, Any]]:
        """加载现有的题目数据"""
        input_file = os.path.join(self.output_dir, "items.jsonl")
        questions = []
        try:
            with open(input_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        questions.append(json.loads(line.strip()))
            print(f"成功加载 {len(questions)} 条题目数据")
            return questions
        except Exception as e:
            print(f"加载题目数据失败: {e}")
            return []
    
    def get_processed_base_ids(self, output_file: str) -> set:
        """获取已处理的原题目ID，用于断点重续"""
        processed_base_ids = set()
        if os.path.exists(output_file):
            try:
                with open(output_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            question = json.loads(line.strip())
                            # 记录原题目的que_id，用于断点重续
                            original_que_id = question.get('original_que_id', '')
                            if original_que_id:
                                processed_base_ids.add(original_que_id)
                print(f"从 {output_file} 中读取到 {len(processed_base_ids)} 条已处理记录")
            except Exception as e:
                print(f"读取已处理记录失败: {e}")
        return processed_base_ids
    
    def generate_high_quality_prompt(self, base_question: Dict[str, Any]) -> str:
        """生成高质量题目的提示词"""
        prompt = f"""
请基于以下题目信息，生成一个结构完整、逻辑清晰、考察点准确的高质量数学题目：

原题目信息：
- 年级：{base_question.get('grade', '')}
- 难度：{base_question.get('difficulty', '')}
- 知识点：{', '.join(base_question.get('knowledge', []))}
- 素养：{', '.join(base_question.get('competence', []))}
- 题型：{base_question.get('type', '')}

请生成一个全新的数学题目，要求：
1. 题目结构完整，逻辑清晰
2. 考察的知识点准确，与素养要求一致
3. 难度适中，符合年级水平
4. 情境设置合理，与问题相关
5. 答案正确，解析详细

请以JSON格式返回，只包含以下核心字段：
- content: 题目内容
- answer: 答案
- analysis: 解析
- options: 选项列表（如果是选择题）

请确保生成的题目是全新的，不要直接复制原题目。
"""
        return prompt
    
    def generate_low_quality_prompt(self, base_question: Dict[str, Any], low_quality_type: str) -> str:
        """生成劣构题目的提示词"""
        # 根据劣构类型生成具体的引导信息
        if low_quality_type == "逻辑死循环":
            problem_guide = "题目条件导致无法得出确定答案，存在逻辑死循环"
        elif low_quality_type == "条件缺失":
            problem_guide = "缺少必要的解题条件，使得题目无法解答"
        elif low_quality_type == "答案错误":
            problem_guide = "提供的答案不正确，与题目逻辑不符"
        elif low_quality_type == "考察知识点不准确":
            problem_guide = "题目与知识点不匹配，考察的内容与知识点无关"
        elif low_quality_type == "素养不一致":
            problem_guide = "题目与素养要求不符，无法体现相应的数学素养"
        elif low_quality_type == "情境和问题不相关":
            problem_guide = "情境设置与数学问题脱节，情境对解题没有帮助"
        else:
            problem_guide = "题目存在明显的质量问题"
        
        prompt = f"""
请基于以下题目信息，生成一个有问题的数学题目：

原题目信息：
- 年级：{base_question.get('grade', '')}
- 难度：{base_question.get('difficulty', '')}
- 知识点：{', '.join(base_question.get('knowledge', []))}
- 素养：{', '.join(base_question.get('competence', []))}
- 题型：{base_question.get('type', '')}

请生成一个有问题的数学题目，要求题目存在以下质量问题：
{problem_guide}

请确保题目的问题明显且自然，不要刻意制造问题。

请以JSON格式返回，只包含以下核心字段：
- content: 题目内容
- answer: 答案
- analysis: 解析
- options: 选项列表（如果是选择题）

请确保生成的题目有明显的质量问题。
"""
        return prompt
    
    def call_llm(self, prompt: str, max_retries: int = 3) -> Dict[str, Any]:
        """调用LLM生成题目核心内容"""
        for attempt in range(max_retries):
            try:
                response = self.llm.chat(prompt, temperature=0.8)
                
                # 尝试解析JSON响应
                if response.startswith('```json'):
                    # 去除代码块标记
                    response = response.replace('```json', '').replace('```', '').strip()
                
                # 清理响应中的非法控制字符
                import re
                # 移除ASCII控制字符（除了制表符、换行符、回车符）
                response = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', response)
                
                # 尝试解析JSON，使用strict=False来处理一些非标准字符
                question_data = json.loads(response, strict=False)
                
                # 验证必要字段（现在AI只返回核心内容）
                required_fields = ['content', 'answer', 'analysis']
                for field in required_fields:
                    if field not in question_data:
                        raise ValueError(f"缺少必要字段: {field}")
                
                # 确保options字段存在（如果是选择题）
                if 'options' not in question_data:
                    question_data['options'] = []
                
                return question_data
                
            except Exception as e:
                print(f"第 {attempt + 1} 次调用失败: {e}")
                if attempt == max_retries - 1:
                    # 最后一次尝试失败时，返回一个默认的错误题目
                    print("所有重试失败，返回默认题目")
                    return {
                        'content': '题目生成失败，请重试',
                        'answer': '无',
                        'analysis': '题目生成过程中出现错误',
                        'options': []
                    }
                time.sleep(2)  # 等待后重试
    
    def build_complete_question(self, base_question: Dict[str, Any], 
                              generated_content: Dict[str, Any],
                              quality_type: str = "high",
                              low_quality_type: str = None) -> Dict[str, Any]:
        """构建完整的题目信息"""
        complete_question = {
            'que_id': str(uuid.uuid4()),  # 生成新的UUID
            'grade': base_question.get('grade', ''),
            'difficulty': base_question.get('difficulty', ''),
            'competence': base_question.get('competence', []),
            'source': 'AI生成',
            'knowledge': base_question.get('knowledge', []),
            'type': base_question.get('type', ''),
            'quality_type': quality_type,  # 记录题目质量类型
            'content': generated_content.get('content', ''),
            'answer': generated_content.get('answer', ''),
            'analysis': generated_content.get('analysis', ''),
            'options': generated_content.get('options', [])
        }
        
        # 如果是劣构题目，记录劣构类型
        if quality_type == "low" and low_quality_type:
            complete_question['low_quality_type'] = low_quality_type
        
        return complete_question
    
    def generate_questions_batch(self, base_questions: List[Dict[str, Any]], 
                               output_file: str, 
                               quality_type: str = "high",
                               batch_size: int = 10,
                               max_workers: int = 5) -> int:
        """批量生成题目"""
        processed_base_ids = self.get_processed_base_ids(output_file)
        questions_to_process = []
        
        # 过滤已处理的题目
        for question in base_questions:
            base_que_id = question.get('que_id', '')
            if base_que_id not in processed_base_ids:
                questions_to_process.append(question)
        
        if not questions_to_process:
            print(f"所有题目已处理完成，共 {len(processed_base_ids)} 条记录")
            return 0
        
        print(f"需要处理 {len(questions_to_process)} 条题目")
        
        successful_count = 0
        lock = threading.Lock()
        
        def process_single_question(question, pbar):
            nonlocal successful_count
            try:
                # 根据质量类型选择提示词
                if quality_type == "high":
                    prompt = self.generate_high_quality_prompt(question)
                    low_quality_type = None
                else:
                    # 随机选择一个劣构类型
                    low_quality_type = random.choice(LOW_QUALITY_TYPES)
                    prompt = self.generate_low_quality_prompt(question, low_quality_type)
                
                # 调用LLM生成核心内容
                generated_content = self.call_llm(prompt)
                
                # 构建完整的题目信息
                complete_question = self.build_complete_question(
                    question, generated_content, quality_type, low_quality_type
                )
                
                # 记录原题目的que_id，用于断点重续
                complete_question['original_que_id'] = question.get('que_id', '')
                
                # 追加写入文件
                with lock:
                    with open(output_file, 'a', encoding='utf-8') as f:
                        f.write(json.dumps(complete_question, ensure_ascii=False) + '\n')
                    successful_count += 1
                    quality_label = "高质量" if quality_type == "high" else "劣构"
                    pbar.set_description(f"生成{quality_label}题目")
                    pbar.set_postfix(成功数=successful_count, 劣构类型=low_quality_type if quality_type == "low" else "")
                
                return True
            except Exception as e:
                print(f"处理题目失败: {e}")
                return False
        
        # 使用线程池并行处理，配合tqdm进度条
        with tqdm(total=len(questions_to_process), desc=f"生成{quality_type}题目") as pbar:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # 一次性提交所有任务
                futures = {executor.submit(process_single_question, question, pbar): question 
                          for question in questions_to_process}
                
                # 按完成顺序处理结果
                for future in as_completed(futures):
                    if future.result():  # 只有在成功生成题目时才更新进度条
                        pbar.update(1)  # 更新进度条
        
        return successful_count
    
    def generate_high_quality_questions(self, max_workers: int = 5):
        """生成高质量题目"""
        print("开始生成高质量题目...")
        base_questions = self.load_existing_questions()
        output_file = os.path.join(self.output_dir, "items_pos.jsonl")
        
        count = self.generate_questions_batch(
            base_questions, 
            output_file, 
            quality_type="high",
            max_workers=max_workers
        )
        
        print(f"高质量题目生成完成，共生成 {count} 条题目")
    
    def generate_low_quality_questions(self, max_workers: int = 5):
        """生成劣构题目"""
        print("开始生成劣构题目...")
        base_questions = self.load_existing_questions()
        output_file = os.path.join(self.output_dir, "items_neg.jsonl")
        
        count = self.generate_questions_batch(
            base_questions, 
            output_file, 
            quality_type="low",
            max_workers=max_workers
        )
        
        print(f"劣构题目生成完成，共生成 {count} 条题目")

def main():
    """主函数"""
    generator = QuestionGenerator()
    
    print("=" * 50)
    print("题目生成器启动")
    print("=" * 50)
    
    # 生成高质量题目
    generator.generate_high_quality_questions(max_workers=10)
    
    print("-" * 30)
    
    # 生成劣构题目
    generator.generate_low_quality_questions(max_workers=10)
    
    print("=" * 50)
    print("题目生成任务完成")
    print("=" * 50)

if __name__ == "__main__":
    main()
