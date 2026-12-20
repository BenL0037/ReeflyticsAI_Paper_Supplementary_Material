#Computes performance metrics per fold of cross-validation.
from ultralytics import YOLO

def main():
    for f in range(4):
        model = YOLO(f'PATH/TO/FOLD_{f}/YOLO/MODEL')
        
        metrics = model.val()
        class_names = metrics.names
        class_indices = metrics.box.ap_class_index
        print("-------------------------------------")
        print(f"Fold {f} Metrics")
        print("-------------------------------------")
        for idx in class_indices:
            name = class_names[idx]
                    
            precision = metrics.box.class_result(idx)[0]
            recall = metrics.box.class_result(idx)[1]
            map50 = metrics.box.class_result(idx)[2]
            map50_95 = metrics.box.class_result(idx)[3]
            f1_score=(2*precision*recall)/(precision+recall)
            print(f"{name}: Precision: {precision:.3f} | Recall: {recall:.3f}| mAP50: {map50:.3f}| mAP50-95 {map50_95:.3f}| F1 Score {f1_score:.3f}|")
        
        print("Overall Metrics:")
        
        for m,v in metrics.results_dict.items():
            print(m,f"{v:.3f}")
        p_mean = metrics.box.mp
        r_mean = metrics.box.mr
        overall_f1 = (2 * p_mean * r_mean) / (p_mean + r_mean)
        print(f"F1 Score {overall_f1:.3f}")
        total_ms = sum(metrics.speed.values())
        print(f"Total image latency: {total_ms:.2f}")
        print("-------------------------------------")
        print("-------------------------------------")
        


if __name__ == '__main__':
    main()
