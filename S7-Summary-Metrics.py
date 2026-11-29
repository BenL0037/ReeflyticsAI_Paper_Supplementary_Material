#Description: Calculates the mean and standard deviation across four cross-validation models for the healthy coral class, bleached coral class, and overall model to generate the values in Table 2 and Table 3. 
from ultralytics import YOLO
import statistics

def main():
    performance_metrics={
        "precisions":{0:[],1:[]},
        "recalls":{0:[],1:[]},
        "map50s":{0:[],1:[]},
        "map50_95s":{0:[],1:[]},
        "f1s":{0:[],1:[]}
    }
    
    for f in range(4):
        model = YOLO(f"PATH/TO/FOLD_{f}/YOLO/MODEL")
        metrics = model.val()
        class_names = metrics.names
        class_indices = metrics.box.ap_class_index
        for idx in class_indices:
           
            precision = metrics.box.class_result(idx)[0]
            recall = metrics.box.class_result(idx)[1]
            map50 = metrics.box.class_result(idx)[2]
            map50_95 = metrics.box.class_result(idx)[3]
            f1_score=(2*precision*recall)/(precision+recall)
            performance_metrics["precisions"][idx].append(precision)
            performance_metrics["recalls"][idx].append(recall)
            performance_metrics["map50s"][idx].append(map50)
            performance_metrics["map50_95s"][idx].append(map50_95)
            performance_metrics["f1s"][idx].append(f1_score)

    print("Performance Metrics: Means")
    print("-------------------------------------")
    
    for k,v in performance_metrics.items():
        overall_sum=0
        for k1,v1 in v.items():
            mean=sum(v1)/len(v1)
            overall_sum+=sum(v1)
            if k1==0:
                name="bleached coral"
            else:
                name="healthy coral"
            print(f"{name} {k} mean: {mean:.3f}")
        print(f"Overall {k} mean: {(overall_sum/8):.3f}\n")

    print("Performance Metrics: Sample Standard Deviations")
    print("-------------------------------------")
    
    for k, v in performance_metrics.items():
        all_fold_values = []
        for k1, v1 in v.items():
            std_dev = statistics.stdev(v1) if len(v1) > 1 else 0.0
            all_fold_values.extend(v1)

            if k1==0:
                name="bleached coral"
            else:
                name="healthy coral"
                
            print(f"{name} {k} sample standard deviation: {std_dev:.3f}")
        
        overall_std = statistics.stdev(all_fold_values)
        print(f"Overall {k} sample standard deviation: {overall_std:.3f}\n")

if __name__ == '__main__':
    main()
            
            
