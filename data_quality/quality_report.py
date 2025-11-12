"""
Generate comprehensive quality assessment report
"""

import json
from pathlib import Path
from datetime import datetime
from anomaly_detector import AnomalyDetector
from quality_checker import QualityChecker

class QualityReportGenerator:
    def __init__(self, data_dir, output_dir):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.anomaly_detector = AnomalyDetector(data_dir)
        self.quality_checker = QualityChecker(data_dir)
        
    def generate_full_report(self):
        """Generate comprehensive quality report"""
        print("="*60)
        print("GENERATING QUALITY ASSESSMENT REPORT")
        print("="*60 + "\n")
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'dataset_path': str(self.data_dir),
            'checks_performed': []
        }
        
        # 1. Data completeness
        print("1. Checking data completeness...")
        completeness = self.quality_checker.check_data_completeness()
        report['completeness'] = completeness
        report['checks_performed'].append('completeness')
        self._print_completeness_summary(completeness)
        
        # 2. Anomaly detection
        print("\n2. Running anomaly detection...")
        anomalies = self.anomaly_detector.detect_all_anomalies()
        report['anomalies'] = self._summarize_anomalies(anomalies)
        report['checks_performed'].append('anomaly_detection')
        self._print_anomaly_summary(anomalies)
        
        # 3. Spatial alignment
        print("\n3. Checking spatial alignment...")
        alignment_issues = self.anomaly_detector.check_spatial_alignment(n_samples=20)
        report['alignment_issues'] = len(alignment_issues)
        report['checks_performed'].append('spatial_alignment')
        print(f"   Found {len(alignment_issues)} alignment issues")
        
        # 4. Intensity consistency
        modality_stats, cv_stats = self.quality_checker.check_intensity_consistency(n_samples=50)
        report['intensity_cv'] = cv_stats
        report['checks_performed'].append('intensity_consistency')
        self._print_intensity_cv(cv_stats)
        
        # 5. Segmentation quality
        print("\n5. Checking segmentation quality...")
        seg_issues = self.quality_checker.check_segmentation_quality(n_samples=50)
        report['segmentation_issues'] = len(seg_issues)
        report['checks_performed'].append('segmentation_quality')
        print(f"   Found {len(seg_issues)} segmentation issues")
        
        # 6. Slice quality
        slice_stats = self.quality_checker.check_slice_quality(n_patients=10)
        report['slice_quality'] = slice_stats
        report['checks_performed'].append('slice_quality')
        
        # Generate final verdict
        verdict = self._generate_verdict(report)
        report['verdict'] = verdict
        
        # Save report
        self._save_report(report)
        self._print_verdict(verdict)
        
        print("\n" + "="*60)
        print("QUALITY ASSESSMENT COMPLETE")
        print(f"Report saved to: {self.output_dir}")
        print("="*60)
        
        return report
    
    def _print_completeness_summary(self, stats):
        """Print completeness statistics"""
        print(f"\n   Total patients: {stats['total_patients']}")
        print(f"   Complete patients: {stats['complete_patients']}")
        print(f"   Incomplete patients: {len(stats['incomplete_patients'])}")
        
        if stats['incomplete_patients']:
            print(f"   First few incomplete: {stats['incomplete_patients'][:5]}")
    
    def _print_anomaly_summary(self, anomalies):
        """Print anomaly detection summary"""
        total_issues = sum(len(issues) for issues in anomalies.values())
        print(f"\n   Total issues found: {total_issues}")
        
        for category, issues in anomalies.items():
            if issues:
                print(f"   - {category}: {len(issues)} issues")
                # Show first few
                for issue in issues[:3]:
                    print(f"      • {issue}")
    
    def _print_intensity_cv(self, cv_stats):
        """Print intensity coefficient of variation"""
        print("\n4. Intensity consistency (Coefficient of Variation):")
        for modality, cv in cv_stats.items():
            status = "✓" if cv < 30 else "⚠"
            print(f"   {status} {modality.upper()}: {cv:.2f}%")
    
    def _summarize_anomalies(self, anomalies):
        """Create summary of anomalies"""
        return {category: len(issues) for category, issues in anomalies.items()}
    
    def _generate_verdict(self, report):
        """Generate overall quality verdict"""
        issues_count = sum([
            len(report.get('completeness', {}).get('incomplete_patients', [])),
            sum(report.get('anomalies', {}).values()),
            report.get('alignment_issues', 0),
            report.get('segmentation_issues', 0)
        ])
        
        if issues_count == 0:
            verdict = {
                'status': 'EXCELLENT',
                'color': 'green',
                'message': 'Dataset is in excellent condition with no issues detected.',
                'recommendation': 'Ready for preprocessing and model training.'
            }
        elif issues_count < 5:
            verdict = {
                'status': 'GOOD',
                'color': 'green',
                'message': f'Dataset is in good condition with {issues_count} minor issues.',
                'recommendation': 'Review minor issues but proceed with caution.'
            }
        elif issues_count < 20:
            verdict = {
                'status': 'ACCEPTABLE',
                'color': 'yellow',
                'message': f'Dataset has {issues_count} issues that should be reviewed.',
                'recommendation': 'Address critical issues before proceeding.'
            }
        else:
            verdict = {
                'status': 'NEEDS ATTENTION',
                'color': 'red',
                'message': f'Dataset has {issues_count} issues requiring attention.',
                'recommendation': 'Carefully review and fix issues before using dataset.'
            }
        
        return verdict
    
    def _print_verdict(self, verdict):
        """Print final verdict"""
        print("\n" + "="*60)
        print(f"VERDICT: {verdict['status']}")
        print("="*60)
        print(f"Message: {verdict['message']}")
        print(f"Recommendation: {verdict['recommendation']}")
    
    def _save_report(self, report):
        """Save report to JSON"""
        report_file = self.output_dir / "quality_report.json"
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"\n   Report saved to: {report_file}")
        
        # Also save text summary
        self._save_text_summary(report)
    
    def _save_text_summary(self, report):
        """Save human-readable text summary"""
        summary_file = self.output_dir / "quality_summary.txt"
        
        with open(summary_file, 'w') as f:
            f.write("="*60 + "\n")
            f.write("DATASET QUALITY ASSESSMENT SUMMARY\n")
            f.write("="*60 + "\n\n")
            
            f.write(f"Timestamp: {report['timestamp']}\n")
            f.write(f"Dataset: {report['dataset_path']}\n\n")
            
            f.write("COMPLETENESS:\n")
            f.write(f"  Total patients: {report['completeness']['total_patients']}\n")
            f.write(f"  Complete: {report['completeness']['complete_patients']}\n\n")
            
            f.write("ANOMALIES:\n")
            for category, count in report['anomalies'].items():
                f.write(f"  {category}: {count}\n")
            f.write("\n")
            
            f.write("VERDICT:\n")
            f.write(f"  Status: {report['verdict']['status']}\n")
            f.write(f"  Message: {report['verdict']['message']}\n")
            f.write(f"  Recommendation: {report['verdict']['recommendation']}\n")


def main():
    DATA_DIR = "data/organized"
    OUTPUT_DIR = "experiments/quality_assessment"
    
    generator = QualityReportGenerator(DATA_DIR, OUTPUT_DIR)
    report = generator.generate_full_report()


if __name__ == "__main__":
    main()