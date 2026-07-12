import os
import cv2
import glob

def augment_dataset(dataset_dir):
    print(f"Augmenting dataset in {dataset_dir}")
    files = glob.glob(os.path.join(dataset_dir, "*.jpg"))
    original_count = len(files)
    print(f"Found {original_count} original images.")
    
    # Check if we need to augment
    if original_count >= 1000:
        print("Dataset already has 1000 or more images.")
        return
        
    target_count = 1000
    needed = target_count - original_count
    
    print(f"Generating {needed} more images using horizontal flipping...")
    
    generated = 0
    for i in range(min(needed, original_count)):
        filepath = files[i]
        filename = os.path.basename(filepath)
        
        # Load image
        img = cv2.imread(filepath)
        if img is None:
            continue
            
        # Horizontal flip
        flipped_img = cv2.flip(img, 1)
        
        # New filename format: [age]_[gender]_[race]_aug_[index].jpg
        parts = filename.split('.')
        new_filename = f"{parts[0]}_aug_{generated}.jpg"
        new_filepath = os.path.join(dataset_dir, new_filename)
        
        cv2.imwrite(new_filepath, flipped_img)
        generated += 1
        
        if generated >= needed:
            break
            
    print(f"Successfully generated {generated} images.")
    
    new_files = glob.glob(os.path.join(dataset_dir, "*.jpg"))
    print(f"Total images in dataset now: {len(new_files)}")

if __name__ == "__main__":
    augment_dataset("dataset")
