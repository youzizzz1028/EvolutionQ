import json
import os
import argparse
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
from typing import List, Dict, Any
import glob

class ResultAnalyzer:
    def __init__(self, data_dir: str = "data/critic"):
        self.data_dir = data_dir
    
    def load_evaluation_results(self, model_name: str = None) -> List[Dict[str, Any]]:
        """加载评估结果"""
        results = []
        
        # 如果指定了模型名，只加载该模型的结果
        if model_name:
            file_pattern = os.path.join(self.data_dir, f"{model_name}_evaluations.jsonl")
            files = [file_pattern]
        else:
            # 加载所有模型的结果
            file_pattern = os.path.join(self.data_dir, "*_evaluations.jsonl")
            files = glob.glob(file_pattern)
        
        for file_path in files:
            if not os.path.exists(file_path):
                print(f"文件不存在: {file_path}")
                continue
                
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            result = json.loads(line.strip())
                            results.append(result)
                print(f"从 {file_path} 加载了 {len([r for r in results if r.get('model_name') == os.path.basename(file_path).replace('_evaluations.jsonl', '')])} 条记录")
            except Exception as e:
                print(f"加载文件失败 {file_path}: {e}")
        
        return results
    
    def calculate_metrics(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """计算评估指标，支持分类计算"""
        if not results:
            return {}
        
        # 按模型分组
        model_results = {}
        for result in results:
            model_name = result.get('model_name', 'unknown')
            if model_name not in model_results:
                model_results[model_name] = []
            model_results[model_name].append(result)
        
        metrics_by_model = {}
        
        for model_name, model_results_list in model_results.items():
            # 分类结果
            real_results = [r for r in model_results_list if r['true_label'] == 1]
            high_quality_results = [r for r in model_results_list if r['true_label'] == 0 and r.get('question_info', {}).get('quality_type') == 'high']
            low_quality_results = [r for r in model_results_list if r['true_label'] == 0 and r.get('question_info', {}).get('quality_type') == 'low']
            
            # 计算总体指标
            y_true_all = [r['true_label'] for r in model_results_list]
            y_pred_all = [r['evaluation_result']['predicted_label'] for r in model_results_list]
            
            accuracy_all = accuracy_score(y_true_all, y_pred_all) if y_true_all else 0
            f1_all = f1_score(y_true_all, y_pred_all, average='binary') if y_true_all else 0
            kappa_all = cohen_kappa_score(y_true_all, y_pred_all) if y_true_all else 0
            
            # 计算真题指标（应该全部预测为1）
            y_true_real = [1] * len(real_results)
            y_pred_real = [r['evaluation_result']['predicted_label'] for r in real_results]
            
            accuracy_real = accuracy_score(y_true_real, y_pred_real) if real_results else 0
            f1_real = f1_score(y_true_real, y_pred_real, average='binary') if real_results else 0
            
            # 计算真题指标（应该全部预测为1）
            if real_results:
                y_true_real = [1] * len(real_results)
                y_pred_real = [r['evaluation_result']['predicted_label'] for r in real_results]
                
                accuracy_real = accuracy_score(y_true_real, y_pred_real)
                f1_real = f1_score(y_true_real, y_pred_real, average='binary')
                
                # 计算详细指标
                tp_real = sum(1 for true, pred in zip(y_true_real, y_pred_real) if true == 1 and pred == 1)
                fp_real = sum(1 for true, pred in zip(y_true_real, y_pred_real) if true == 1 and pred == 0)
                fn_real = sum(1 for true, pred in zip(y_true_real, y_pred_real) if true == 1 and pred == 1)
                
                precision_real = tp_real / (tp_real + fp_real) if (tp_real + fp_real) > 0 else 0
                recall_real = tp_real / (tp_real + fn_real) if (tp_real + fn_real) > 0 else 0
            else:
                accuracy_real = 0
                f1_real = 0
                tp_real = 0
                fp_real = 0
                fn_real = 0
                precision_real = 0
                recall_real = 0
            
            # 计算高质量合成题目指标（应该全部预测为0）
            if high_quality_results:
                y_true_high = [0] * len(high_quality_results)
                y_pred_high = [r['evaluation_result']['predicted_label'] for r in high_quality_results]
                
                accuracy_high = accuracy_score(y_true_high, y_pred_high)
                
                # 手动计算详细指标
                tp_high = sum(1 for true, pred in zip(y_true_high, y_pred_high) if true == 0 and pred == 0)
                fp_high = sum(1 for true, pred in zip(y_true_high, y_pred_high) if true == 0 and pred == 1)
                fn_high = sum(1 for true, pred in zip(y_true_high, y_pred_high) if true == 0 and pred == 0)
                
                precision_high = tp_high / (tp_high + fp_high) if (tp_high + fp_high) > 0 else 0
                recall_high = tp_high / (tp_high + fn_high) if (tp_high + fn_high) > 0 else 0
                f1_high = 2 * precision_high * recall_high / (precision_high + recall_high) if (precision_high + recall_high) > 0 else 0
                
                print(f"高质量合成预测分布: 预测为0={y_pred_high.count(0)}, 预测为1={y_pred_high.count(1)}")
                print(f"高质量合成详细指标: TP={tp_high}, FP={fp_high}, FN={fn_high}, Precision={precision_high:.4f}, Recall={recall_high:.4f}, F1={f1_high:.4f}")
            else:
                accuracy_high = 0
                f1_high = 0
                tp_high = 0
                fp_high = 0
                fn_high = 0
                precision_high = 0
                recall_high = 0
            
            # 计算低质量合成题目指标（应该全部预测为0）
            if low_quality_results:
                y_true_low = [0] * len(low_quality_results)
                y_pred_low = [r['evaluation_result']['predicted_label'] for r in low_quality_results]
                
                accuracy_low = accuracy_score(y_true_low, y_pred_low)
                
                # 手动计算详细指标
                tp_low = sum(1 for true, pred in zip(y_true_low, y_pred_low) if true == 0 and pred == 0)
                fp_low = sum(1 for true, pred in zip(y_true_low, y_pred_low) if true == 0 and pred == 1)
                fn_low = sum(1 for true, pred in zip(y_true_low, y_pred_low) if true == 0 and pred == 0)
                
                precision_low = tp_low / (tp_low + fp_low) if (tp_low + fp_low) > 0 else 0
                recall_low = tp_low / (tp_low + fn_low) if (tp_low + fn_low) > 0 else 0
                f1_low = 2 * precision_low * recall_low / (precision_low + recall_low) if (precision_low + recall_low) > 0 else 0
                
                print(f"低质量合成预测分布: 预测为0={y_pred_low.count(0)}, 预测为1={y_pred_low.count(1)}")
                print(f"低质量合成详细指标: TP={tp_low}, FP={fp_low}, FN={fn_low}, Precision={precision_low:.4f}, Recall={recall_low:.4f}, F1={f1_low:.4f}")
            else:
                accuracy_low = 0
                f1_low = 0
                tp_low = 0
                fp_low = 0
                fn_low = 0
                precision_low = 0
                recall_low = 0
            
            metrics_by_model[model_name] = {
                'overall': {
                    'accuracy': accuracy_all,
                    'f1_score': f1_all,
                    'cohen_kappa': kappa_all,
                    'total_samples': len(model_results_list)
                },
                'real_questions': {
                    'accuracy': accuracy_real,
                    'f1_score': f1_real,
                    'precision': precision_real,
                    'recall': recall_real,
                    'tp': tp_real,
                    'fp': fp_real,
                    'fn': fn_real,
                    'total_samples': len(real_results)
                },
                'high_quality_synthetic': {
                    'accuracy': accuracy_high,
                    'f1_score': f1_high,
                    'precision': precision_high,
                    'recall': recall_high,
                    'tp': tp_high,
                    'fp': fp_high,
                    'fn': fn_high,
                    'total_samples': len(high_quality_results)
                },
                'low_quality_synthetic': {
                    'accuracy': accuracy_low,
                    'f1_score': f1_low,
                    'precision': precision_low,
                    'recall': recall_low,
                    'tp': tp_low,
                    'fp': fp_low,
                    'fn': fn_low,
                    'total_samples': len(low_quality_results)
                }
            }
        
        return metrics_by_model
    
    def save_metrics_report(self, metrics_by_model: Dict[str, Any]):
        """保存评估指标报告，包含所有模型的比较"""
        report_file = os.path.join(self.data_dir, "comparison_report.md")
        
        report_content = "# 模型评估结果比较报告\n\n"
        
        for model_name, metrics in metrics_by_model.items():
            report_content += f"## {model_name} 评估结果\n\n"
            
            report_content += "### 总体评估指标\n\n"
            report_content += "| 指标 | 值 |\n"
            report_content += "|------|-----|\n"
            report_content += f"| 准确率 (Accuracy) | {metrics['overall'].get('accuracy', 0):.4f} |\n"
            report_content += f"| F1分数 | {metrics['overall'].get('f1_score', 0):.4f} |\n"
            report_content += f"| Cohen's Kappa | {metrics['overall'].get('cohen_kappa', 0):.4f} |\n"
            report_content += f"| 总样本数 | {metrics['overall'].get('total_samples', 0)} |\n\n"
            
            report_content += "### 分类评估效果\n\n"
            report_content += f"- **真题评估效果**: 准确率={metrics['real_questions'].get('accuracy', 0):.4f}, F1={metrics['real_questions'].get('f1_score', 0):.4f}, 样本数={metrics['real_questions'].get('total_samples', 0)}\n"
            report_content += f"- **高质量合成题目**: 准确率={metrics['high_quality_synthetic'].get('accuracy', 0):.4f}, F1={metrics['high_quality_synthetic'].get('f1_score', 0):.4f}, 样本数={metrics['high_quality_synthetic'].get('total_samples', 0)}\n"
            report_content += f"- **低质量合成题目**: 准确率={metrics['low_quality_synthetic'].get('accuracy', 0):.4f}, F1={metrics['low_quality_synthetic'].get('f1_score', 0):.4f}, 样本数={metrics['low_quality_synthetic'].get('total_samples', 0)}\n\n"
        
        # 添加模型比较表格
        report_content += "## 模型性能比较\n\n"
        report_content += "| 模型 | 总体准确率 | 总体F1 | 真题准确率 | 高质量合成准确率 | 低质量合成准确率 |\n"
        report_content += "|------|-----------|--------|-----------|-----------------|-----------------|\n"
        
        for model_name, metrics in metrics_by_model.items():
            report_content += f"| {model_name} | {metrics['overall'].get('accuracy', 0):.4f} | {metrics['overall'].get('f1_score', 0):.4f} | {metrics['real_questions'].get('accuracy', 0):.4f} | {metrics['high_quality_synthetic'].get('accuracy', 0):.4f} | {metrics['low_quality_synthetic'].get('accuracy', 0):.4f} |\n"
        
        report_content += "\n## 详细说明\n\n"
        report_content += "### 准确率 (Accuracy)\n"
        report_content += "- 定义：正确分类的样本比例\n\n"
        report_content += "### F1分数\n"
        report_content += "- 定义：精确率和召回率的调和平均数\n\n"
        report_content += "### Cohen's Kappa\n"
        report_content += "- 定义：衡量分类器与随机分类的一致性\n\n"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"比较报告已保存到: {report_file}")
    
    def save_individual_reports(self, metrics_by_model: Dict[str, Any]):
        """为每个模型保存单独的评估报告"""
        for model_name, metrics in metrics_by_model.items():
            report_file = os.path.join(self.data_dir, f"{model_name}_metrics.md")
            
            report_content = f"""# {model_name} 题目评估指标报告

## 总体评估指标

| 指标 | 值 |
|------|-----|
| 准确率 (Accuracy) | {metrics['overall'].get('accuracy', 0):.4f} |
| F1分数 | {metrics['overall'].get('f1_score', 0):.4f} |
| Cohen's Kappa | {metrics['overall'].get('cohen_kappa', 0):.4f} |
| 总样本数 | {metrics['overall'].get('total_samples', 0)} |

## 分类评估效果

### 真题评估效果
- 准确率：{metrics['real_questions'].get('accuracy', 0):.4f}
- F1分数：{metrics['real_questions'].get('f1_score', 0):.4f}
- 精确率 (Precision)：{metrics['real_questions'].get('precision', 0):.4f}
- 召回率 (Recall)：{metrics['real_questions'].get('recall', 0):.4f}
- 真正例 (TP)：{metrics['real_questions'].get('tp', 0)}
- 假正例 (FP)：{metrics['real_questions'].get('fp', 0)}
- 假负例 (FN)：{metrics['real_questions'].get('fn', 0)}
- 样本数：{metrics['real_questions'].get('total_samples', 0)}

### 高质量合成题目评估效果
- 准确率：{metrics['high_quality_synthetic'].get('accuracy', 0):.4f}
- F1分数：{metrics['high_quality_synthetic'].get('f1_score', 0):.4f}
- 精确率 (Precision)：{metrics['high_quality_synthetic'].get('precision', 0):.4f}
- 召回率 (Recall)：{metrics['high_quality_synthetic'].get('recall', 0):.4f}
- 真正例 (TP)：{metrics['high_quality_synthetic'].get('tp', 0)}
- 假正例 (FP)：{metrics['high_quality_synthetic'].get('fp', 0)}
- 假负例 (FN)：{metrics['high_quality_synthetic'].get('fn', 0)}
- 样本数：{metrics['high_quality_synthetic'].get('total_samples', 0)}

### 低质量合成题目评估效果
- 准确率：{metrics['low_quality_synthetic'].get('accuracy', 0):.4f}
- F1分数：{metrics['low_quality_synthetic'].get('f1_score', 0):.4f}
- 精确率 (Precision)：{metrics['low_quality_synthetic'].get('precision', 0):.4f}
- 召回率 (Recall)：{metrics['low_quality_synthetic'].get('recall', 0):.4f}
- 真正例 (TP)：{metrics['low_quality_synthetic'].get('tp', 0)}
- 假正例 (FP)：{metrics['low_quality_synthetic'].get('fp', 0)}
- 假负例 (FN)：{metrics['low_quality_synthetic'].get('fn', 0)}
- 样本数：{metrics['low_quality_synthetic'].get('total_samples', 0)}

## 详细说明

### 准确率 (Accuracy)
- 定义：正确分类的样本比例
- 公式：(TP + TN) / (TP + TN + FP + FN)

### F1分数
- 定义：精确率和召回率的调和平均数
- 公式：2 × (Precision × Recall) / (Precision + Recall)

### 精确率 (Precision)
- 定义：预测为正例的样本中真正为正例的比例
- 公式：TP / (TP + FP)

### 召回率 (Recall)
- 定义：真正为正例的样本中被正确预测为正例的比例
- 公式：TP / (TP + FN)

### Cohen's Kappa
- 定义：衡量分类器与随机分类的一致性

## 评估结果总结

模型 {model_name} 在题目质量评估任务中表现如上所述。详细指标显示了模型在不同类型题目上的分类性能。
"""
            
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(report_content)
            
            print(f"单个模型报告已保存到: {report_file}")
    
    def analyze_defect_types(self, results: List[Dict[str, Any]]):
        """分析缺陷类型分布"""
        defect_stats = {}
        
        for result in results:
            if result['evaluation_result'].get('predicted_label') == 0:
                defect_type = result['evaluation_result'].get('defect_type', '未知')
                model_name = result.get('model_name', 'unknown')
                
                if model_name not in defect_stats:
                    defect_stats[model_name] = {}
                
                if defect_type not in defect_stats[model_name]:
                    defect_stats[model_name][defect_type] = 0
                defect_stats[model_name][defect_type] += 1
        
        # 保存缺陷类型分析报告
        defect_report_file = os.path.join(self.data_dir, "defect_analysis.md")
        
        report_content = "# 缺陷类型分析报告\n\n"
        
        for model_name, defects in defect_stats.items():
            report_content += f"## {model_name} 缺陷类型分布\n\n"
            total_defects = sum(defects.values())
            
            report_content += "| 缺陷类型 | 数量 | 比例 |\n"
            report_content += "|----------|------|------|\n"
            
            for defect_type, count in defects.items():
                percentage = (count / total_defects * 100) if total_defects > 0 else 0
                report_content += f"| {defect_type} | {count} | {percentage:.1f}% |\n"
            
            report_content += f"| **总计** | **{total_defects}** | **100%** |\n\n"
        
        with open(defect_report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"缺陷类型分析报告已保存到: {defect_report_file}")
    
    def run_analysis(self, model_name: str = None):
        """运行完整的分析流程"""
        print("开始分析评估结果...")
        
        # 加载评估结果
        results = self.load_evaluation_results(model_name)
        
        if not results:
            print("没有找到评估结果")
            return
        
        print(f"总共加载了 {len(results)} 条评估记录")
        
        # 计算评估指标
        metrics_by_model = self.calculate_metrics(results)
        
        if not metrics_by_model:
            print("无法计算评估指标")
            return
        
        # 保存报告
        self.save_individual_reports(metrics_by_model)
        self.save_metrics_report(metrics_by_model)
        self.analyze_defect_types(results)
        
        print("分析完成")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="评估结果分析器")
    parser.add_argument("--model", type=str, default=None,
                       help="指定要分析的模型（不指定则分析所有模型）")
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("评估结果分析器启动")
    if args.model:
        print(f"分析模型: {args.model}")
    else:
        print("分析所有模型")
    print("=" * 50)
    
    analyzer = ResultAnalyzer()
    analyzer.run_analysis(args.model)
    
    print("=" * 50)
    print("分析任务完成")
    print("=" * 50)

if __name__ == "__main__":
    main()
