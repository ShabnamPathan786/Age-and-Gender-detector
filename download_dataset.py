import os
import glob
from datasets import load_dataset
from PIL import Image

def main():
    dataset_dir = 'dataset'
    
    # 1. Clear existing dataset
    print("Clearing existing dataset...")
    files = glob.glob(os.path.join(dataset_dir, '*.jpg'))
    for f in files:
        os.remove(f)
    print(f"Removed {len(files)} files.")
    
    # 2. Download new dataset
    print("Downloading UTKFace from HuggingFace...")
    ds = load_dataset('deedax/UTK-Face-Revised', split='train')
    
    # Check what columns exist to be safe
    print("Columns in dataset:", ds.column_names)
    
    # 3. The dataset 'train' split only contains 7623 images, so we use all of them
    # Shuffle the dataset
    ds = ds.shuffle(seed=42).select(range(7623))
    
    print(f"Saving {len(ds)} images...")
    
    # Ensure directory exists
    os.makedirs(dataset_dir, exist_ok=True)
    
    for i, item in enumerate(ds):
        # Fallbacks in case columns are named differently
        # Usually it's 'image', 'age', 'gender'
        img = item.get('image', item.get('Image'))
        age = item.get('age', item.get('Age'))
        gender = item.get('gender', item.get('Gender'))
        
        
        # Save image
        filename = f"{age}_{gender}_0_{i}.jpg"
        filepath = os.path.join(dataset_dir, filename)
        
        if img.mode != 'RGB':
            img = img.convert('RGB')
            
        img.save(filepath)
        
        if (i+1) % 500 == 0:
            print(f"Saved {i+1} images...")
            
    print("Dataset successfully replaced!")

if __name__ == '__main__':
    main()
