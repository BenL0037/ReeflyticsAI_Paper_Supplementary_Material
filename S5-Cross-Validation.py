#Description: Trains YOLO26n models using 4-fold cross-validation.
import os
import yaml
from pathlib import Path
import pandas as pd
from ultralytics import YOLO

def main():
    dataset = Path("PATH/TO/IMAGE_AND_LABEL/DATASET")
    images = dataset / "images"

    data = []
    valid_extensions = {".jpg", ".jpeg", ".png"}

    for image_path in images.iterdir():
        if not image_path.is_file():
            continue
        if image_path.suffix.lower() not in valid_extensions:
            continue

        basename = image_path.name
        end_index = basename.find("F")
        if end_index == -1:
            raise ValueError(f"Cannot find 'F' in filename: {basename}")

        group_name = basename[:end_index]

        is_augmented = "aug1" in basename.lower()
        
        data.append({
            "image_path": str(image_path.resolve()),
            "label_path": str(dataset / "labels" / f"{image_path.stem}.txt"),
            "group": group_name,
            "is_augmented": is_augmented
        })

    df = pd.DataFrame(data)

    #Manual Folds
    manual_folds = {
        0: ["WebsiteBleachedCoral1", "BleachedCoral2", "BleachedCoral3", "BleachedCoral7", "HealthyCoral2", "HealthyCoral4"],
        1: ["WebsiteBleachedCoral2", "BleachedCoral1", "BleachedCoral4", "BleachedCoral6", "BleachedCoral9", "BleachedCoral11", "BleachedCoral13", "HealthyCoral3"],
        2: ["WebsiteBleachedCoral3", "BleachedCoral12", "HealthyCoral5", "HealthyCoral6", "HealthyCoral7"],
        3: ["WebsiteBleachedCoral4", "BleachedCoral5", "BleachedCoral8", "BleachedCoral10", "HealthyCoral1"]
    }

    #Assign all images to folds
    group_to_fold = {group: fold for fold, groups_in_fold in manual_folds.items() for group in groups_in_fold}
    df["fold"] = df["group"].map(group_to_fold)

    #Error checking
    if df["fold"].isna().any():
        missing = df.loc[df["fold"].isna(), "group"].unique()
        raise ValueError(f"These groups have not been assigned: {list(missing)}")
    all_groups = [group for groups_in_fold in manual_folds.values() for group in groups_in_fold]
    if len(all_groups) != len(set(all_groups)):
        raise ValueError("A group has been assigned to multiple folds.")

    fold_results = []
    for fold in range(4):
        fold_df = df[df["fold"] == fold]
        original_count = (~fold_df["is_augmented"]).sum()
        augmented_count = fold_df["is_augmented"].sum()
        print(f"Fold {fold}: {len(fold_df)} total images, {original_count} original, {augmented_count} augmented, {fold_df['group'].nunique()} groups")
        
    #Four-fold cross-validation training main loop
    for fold in range(4):
        print(f"\n------- Starting Training for Fold {fold} --------\n")

        #Training and validation preparations
        train_df = df[df["fold"] != fold]
        val_df = df[(df["fold"] == fold) &(~df["is_augmented"])]

        train_imgs = train_df["image_path"].tolist()
        val_imgs = val_df["image_path"].tolist()

        fold_dir = Path(f"run1folds/fold_{fold}").resolve()
        fold_dir.mkdir(parents=True, exist_ok=True)

        train_txt_path = fold_dir / "train.txt"
        val_txt_path = fold_dir / "val.txt"

        with open(train_txt_path, "w") as f:
            f.write("\n".join(train_imgs))

        with open(val_txt_path, "w") as f:
            f.write("\n".join(val_imgs))

        yaml_content = {
            "path": str(dataset.resolve()),
            "train": str(train_txt_path),
            "val": str(val_txt_path),
            "names": {0: "bleached coral",1: "healthy coral"}
        }

        yaml_file_path = fold_dir / "config.yaml"

        with open(yaml_file_path, "w") as f:
            yaml.safe_dump(yaml_content, f)

        print(f"Training images: {len(train_imgs)}")
        print(f"Training augmented images:{train_df['is_augmented'].sum()}")
        print(f"Validation images: {len(val_imgs)}")
        print("Validation augmented images: 0")
        print(f"Validation groups: {val_df['group'].unique().tolist()}")

        model = YOLO("yolo26n.pt")

        #Train with hyperparameters
        results = model.train(
            data=str(yaml_file_path),
            epochs=200,
            imgsz=640,
            batch=16,
            seed=42,
            patience=50,
            workers=8,
            optimizer="AdamW",
            lr0=0.001,
            lrf=0.1, 
            deterministic=True,
            project="PATH/TO/PROJECT",
            name=f"yolo26_fold_{fold}",
            resume=False,
            exist_ok=False,
            device=0
        )

        fold_results.append(results)


if __name__ == "__main__":
    main()
