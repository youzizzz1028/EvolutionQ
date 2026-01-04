import json
import os
import argparse
from typing import Dict, Any, List

class EvaluationDataPatcher:
    def __init__(self, data_dir: str = "data", critic_dir: str = "data/critic"):
        self.data_dir = data_dir
        self.critic_dir = critic_dir
    
    def load_original_questions(self) -> Dict[str, Dict[str, Any]]:
        """加载原始题目数据，建立ID到题目的映射"""
        questions_map = {}
        
        # 加载真题
        real_file = os.path.join(self.data_dir, "items.jsonl")
        if os.path.exists(real_file):
            with open(real_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        question = json.loads(line.strip())
                        question_id = question.get('que_id', '')
                        if question_id:
                            question['quality_type'] = 'real'
                            question['question_type'] = 'real'
                            questions_map[question_id] = question
        
        # 加载高质量合成题目
        high_quality_file = os.path.join(self.data_dir, "items_pos.jsonl")
        if os.path.exists(high_quality_file):
            with open(high_quality_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        question = json.loads(line.strip())
                        question_id = question.get('que_id', '')
                        if question_id:
                            question['quality_type'] = 'high'
                            question['question_type'] = 'high_quality'
                            questions_map[question_id] = question
        
        # 加载低质量合成题目
        low_quality_file = os.path.join(self.data_dir, "items_neg.jsonl")
        if os.path.exists(low_quality_file):
            with open(low_quality_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        question = json.loads(line.strip())
                        question_id = question.get('que_id', '')
                        if question_id:
                            question['quality_type'] = 'low'
                            question['question_type'] = 'low_quality'
                            questions_map[question_id] = question
        
        print(f"成功加载 {len(questions_map)} 条原始题目数据")
        return questions_map
    
    def patch_evaluation_file(self, file_path: str, questions_map: Dict[str, Dict[str, Any]]):
        """修补单个评估结果文件"""
        if not os.path.exists(file_path):
            print(f"文件不存在: {file_path}")
            return 0
        
        updated_count = 0
        temp_file = file_path + '.tmp'
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f_in, \
                 open(temp_file, 'w', encoding='utf-8') as f_out:
                
                for line in f_in:
                    if not line.strip():
                        f_out.write(line)
                        continue
                    
                    try:
                        result = json.loads(line.strip())
                        question_id = result.get('question_id', '')
                        
                        if question_id and question_id in questions_map:
                            original_question = questions_map[question_id]
                            
                            # 添加缺失的字段
                            if 'quality_type' not in result.get('question_info', {}):
                                result['question_info']['quality_type'] = original_question.get('quality_type', 'unknown')
                            
                            if 'question_type' not in result.get('question_info', {}):
                                result['question_info']['question_type'] = original_question.get('question_type', 'unknown')
                            
                            updated_count += 1
                        
                        # 写入更新后的记录
                        f_out.write(json.dumps(result, ensure_ascii=False) + '\n')
                    
                    except json.JSONDecodeError as e:
                        print(f"JSON解析错误: {e}")
                        f_out.write(line)  # 保留原始行
                    
            # 替换原文件
            os.replace(temp_file, file_path)
            print(f"成功更新 {file_path}，修补了 {updated_count} 条记录")
            return updated_count
            
        except Exception as e:
            print(f"修补文件失败 {file_path}: {e}")
            if os.path.exists(temp_file):
                os.remove(temp_file)
            return 0
    
    def run_patch(self):
        """运行补丁程序"""
        print("开始修补评估数据...")
        
        # 加载原始题目数据
        questions_map = self.load_original_questions()
        if not questions_map:
            print("无法加载原始题目数据")
            return
        
        # 查找所有评估结果文件
        import glob
        evaluation_files = glob.glob(os.path.join(self.critic_dir, "*_evaluations.jsonl"))
        
        if not evaluation_files:
            print("未找到评估结果文件")
            return
        
        total_updated = 0
        for file_path in evaluation_files:
            print(f"\n处理文件: {file_path}")
            updated_count = self.patch_evaluation_file(file_path, questions_map)
            total_updated += updated_count
        
        print(f"\n补丁完成！总共修补了 {total_updated} 条记录")
        
        # 重新生成分析报告
        print("\n重新生成分析报告...")
        try:
            from result_analyzer import ResultAnalyzer
            analyzer = ResultAnalyzer(self.critic_dir)
            analyzer.run_analysis()
            print("分析报告重新生成完成")
        except Exception as e:
            print(f"重新生成分析报告失败: {e}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="评估数据补丁程序")
    parser.add_argument("--data-dir", type=str, default="data",
                       help="原始题目数据目录")
    parser.add_argument("--critic-dir", type=str, default="data/critic",
                       help="评估结果目录")
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("评估数据补丁程序启动")
    print("=" * 50)
    
    patcher = EvaluationDataPatcher(args.data_dir, args.critic_dir)
    patcher.run_patch()
    
    print("=" * 50)
    print("补丁程序完成")
    print("=" * 50)

if __name__ == "__main__":
    main()
