import pandas as pd
import glob
import os

path = os.path.join(os.getcwd(), 'dataset') 

all_files = sorted(glob.glob(os.path.join(path, "*.csv.gz")))

print(f"Searching in: {path}")
print(f"Files found: {len(all_files)}")

if len(all_files) == 0:
    print("No file found there is might some error.")
else:
    df_list = []
    
    for i, filename in enumerate(all_files, start=1):
        try:
            df = pd.read_csv(filename, compression='gzip')
            
            user_id = f"User_{i:02d}" 
            
            df.insert(0, 'user_uuid', user_id)
            
            df_list.append(df)
            print(f"Loaded {os.path.basename(filename)} as {user_id}")
            
        except Exception as e:
            print(f"Error loading {filename}: {e}")

    if df_list:
        combined_df = pd.concat(df_list, axis=0, ignore_index=True)
        
        combined_df.to_csv('combined_data.csv', index=False)
        print(f"\nSuccess! Final Data Shape: {combined_df.shape}")