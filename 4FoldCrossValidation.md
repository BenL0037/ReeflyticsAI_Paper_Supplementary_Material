## 4-Fold Cross-Validation
**Description**: Details which data sources were assigned to each of the 4 folds. Maintains strict source-level independence and includes the withholding of all augmented variations from validation partitions. Per-class image and instance counts for each fold are displayed in **Table 1**
|Fold Number| Validation Datasets|Bleached Instances|Healthy Instances| Total Bleached Images | Total Healthy Images | 
|-----| -----| -----| -----|-----|-----|
|0| WebsiteBleachedCoral1; BleachedCoral2; BleachedCoral3; BleachedCoral7; HealthyCoral2; HealthyCoral4|243	 |315| 36 | 84 |
|1| WebsiteBleachedCoral2; BleachedCoral1; BleachedCoral4; BleachedCoral6; BleachedCoral9; BleachedCoral11; BleachedCoral13; HealthyCoral3| 254	|873 |46|201|
|2| WebsiteBleachedCoral3; BleachedCoral12; HealthyCoral5; HealthyCoral6; Healthy Coral 7|344 |245 |102|67|
|3| WebsiteBleachedCoral4; BleachedCoral5; BleachedCoral8; BleachedCoral10; HealthyCoral1|240 |541 |58|113|
