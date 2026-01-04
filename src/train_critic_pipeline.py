import os
import sys
import argparse
import subprocess

def run_data_filter():
    """运行数据筛选"""
    print("=" * 50)
    print("开始数据筛选流程")
    print("=" * 50)
    
    try:
        # 运行数据筛选脚本
        result = subprocess.run([
            sys.executable, "src/data_filter.py"
        ], capture_output=True, text=True, cwd=os.getcwd())
        
        if result.returncode == 0:
            print("数据筛选完成")
            print(result.stdout)
        else:
            print("数据筛选失败")
            print(result.stderr)
            return False
            
    except Exception as e:
        print(f"运行数据筛选脚本时出错: {e}")
        return False
    
    return True

def run_data_synthesis(workers: int = 5):
    """运行数据合成"""
    print("=" * 50)
    print("开始数据合成流程")
    print("=" * 50)
    
    try:
        # 运行数据合成脚本
        result = subprocess.run([
            sys.executable, "src/data_synthesizer.py", 
            "--workers", str(workers)
        ], capture_output=True, text=True, cwd=os.getcwd())
        
        if result.returncode == 0:
            print("数据合成完成")
            print(result.stdout)
        else:
            print("数据合成失败")
            print(result.stderr)
            return False
            
    except Exception as e:
        print(f"运行数据合成脚本时出错: {e}")
        return False
    
    return True

def check_prerequisites():
    """检查前置条件"""
    # 检查输入文件是否存在
    input_file = "data/critic/gemini-3-flash-preview_evaluations.jsonl"
    if not os.path.exists(input_file):
        print(f"错误：输入文件不存在: {input_file}")
        print("请确保已经运行了题目评估流程，生成了评估数据")
        return False
    
    # 检查输出目录
    output_dir = "data/train_critic"
    os.makedirs(output_dir, exist_ok=True)
    
    return True

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="训练判别模型数据准备流水线")
    parser.add_argument("--step", type=str, choices=["filter", "synthesis", "all"], 
                       default="all", help="运行步骤：filter(仅筛选), synthesis(仅合成), all(全部)")
    parser.add_argument("--workers", type=int, default=5,
                       help="并发工作线程数（仅对合成步骤有效）")
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("训练判别模型数据准备流水线")
    print(f"运行步骤: {args.step}")
    print(f"工作线程数: {args.workers}")
    print("=" * 50)
    
    # 检查前置条件
    if not check_prerequisites():
        print("前置条件检查失败，程序退出")
        return
    
    success = True
    
    if args.step in ["filter", "all"]:
        success = run_data_filter()
        if not success:
            print("数据筛选步骤失败，程序退出")
            return
    
    if args.step in ["synthesis", "all"] and success:
        # 对于合成步骤，需要先检查是否有负样本数据
        neg_file = "data/train_critic/gemini-3-flash-preview_evaluations_neg.jsonl"
        if not os.path.exists(neg_file):
            print(f"错误：负样本数据文件不存在: {neg_file}")
            print("请先运行数据筛选步骤生成负样本数据")
            if args.step == "synthesis":
                return
        
        success = run_data_synthesis(args.workers)
        if not success:
            print("数据合成步骤失败")
    
    print("=" * 50)
    if success:
        print("数据准备流水线执行完成")
        
        # 统计结果
        pos_file = "data/train_critic/gemini-3-flash-preview_evaluations_pos.jsonl"
        neg_file = "data/train_critic/gemini-3-flash-preview_evaluations_neg.jsonl"
        synthetic_file = "data/train_critic/gemini-3-flash-preview_evaluations_synthetic.jsonl"
        
        def count_lines(file_path):
            if os.path.exists(file_path):
                with open(file_path, 'r', encoding='utf-8') as f:
                    return sum(1 for _ in f)
            return 0
        
        pos_count = count_lines(pos_file)
        neg_count = count_lines(neg_file)
        synthetic_count = count_lines(synthetic_file)
        
        print(f"正样本数据: {pos_count} 条")
        print(f"负样本数据: {neg_count} 条") 
        print(f"合成数据: {synthetic_count} 条")
        print(f"总计训练数据: {pos_count + synthetic_count} 条")
    else:
        print("数据准备流水线执行失败")
    print("=" * 50)

if __name__ == "__main__":
    main()
