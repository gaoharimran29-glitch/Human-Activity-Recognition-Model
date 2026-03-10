import pandas as pd
import numpy as np

# 1. Load Data
df = pd.read_csv(r'combined_data.csv')
print("Original Shape: ", df.shape)

# 2. Define Required Columns
required_features = [

    # --- Motion Sensors (MOST IMPORTANT) ---
    'raw_acc:magnitude_stats:mean',
    'raw_acc:magnitude_stats:std',
    'raw_acc:magnitude_stats:percentile25',
    'raw_acc:magnitude_stats:percentile50',
    'raw_acc:magnitude_stats:percentile75',

    'raw_acc:3d:mean_x',
    'raw_acc:3d:mean_y',
    'raw_acc:3d:mean_z',
    'raw_acc:3d:std_x',
    'raw_acc:3d:std_y',
    'raw_acc:3d:std_z',

    'proc_gyro:magnitude_stats:mean',
    'proc_gyro:magnitude_stats:std',
    'proc_gyro:3d:mean_x',
    'proc_gyro:3d:mean_y',
    'proc_gyro:3d:mean_z',
    'proc_gyro:3d:std_x',
    'proc_gyro:3d:std_y',
    'proc_gyro:3d:std_z',

    # --- Location (movement detection) ---
    'location:min_speed',
    'location:max_speed',
    'location:log_latitude_range',
    'location:log_longitude_range',

    # --- Environment ---
    'lf_measurements:light',
    'lf_measurements:screen_brightness',

    # --- Phone Context ---
    'discrete:ringer_mode:is_normal',
    'discrete:ringer_mode:is_silent_no_vibrate',
    'discrete:wifi_status:is_reachable_via_wifi',
    'discrete:battery_state:is_charging',

    # --- Audio ---
    'audio_properties:max_abs_value',

    # --- Labels ---
    'label:LYING_DOWN',
    'label:SITTING',
    'label:OR_standing',
    'label:FIX_walking',
    'label:FIX_running',
    'label:STROLLING',

    'label:STAIRS_-_GOING_UP',
    'label:STAIRS_-_GOING_DOWN',

    'label:BICYCLING',
    'label:IN_A_CAR',
    'label:ON_A_BUS',
    'label:DRIVE_-_I_M_THE_DRIVER',
    'label:DRIVE_-_I_M_A_PASSENGER',

    'label:SLEEPING',

    'label:OR_exercise',
    'label:AT_THE_GYM',

    'label:COOKING',
    'label:CLEANING',
    'label:DOING_LAUNDRY',
    'label:WASHING_DISHES',

    'label:EATING',
    'label:WATCHING_TV',
    'label:SURFING_THE_INTERNET',

    'label:IN_CLASS',
    'label:IN_A_MEETING',
    'label:LAB_WORK',
    'label:COMPUTER_WORK'

]

# 3. Filter only required columns first
df_final = df[required_features].copy()
print("Shape After Column Selection: ", df_final.shape)

# 4. Identify Label vs Feature columns within the SELECTED list
label_cols = [col for col in df_final.columns if col.startswith('label:')]
feature_cols = [col for col in df_final.columns if col not in label_cols + ['user_uuid', 'timestamp', 'label_source']]

print(f"Cleaning {len(feature_cols)} features and {len(label_cols)} labels...")

# 5. Handle Nulls in Labels (Fill with 0.0)
df_final[label_cols] = df_final[label_cols].fillna(0.0)
df_final[label_cols] = df_final[label_cols].apply(lambda x: np.where(x >= 0.5, 1.0, 0.0))

# 6. Handle Nulls in Features (Fill with Mean)
df_final[feature_cols] = df_final[feature_cols].fillna(df_final[feature_cols].mean())
for col in feature_cols:
    lower_limit = df_final[col].quantile(0.01)
    upper_limit = df_final[col].quantile(0.99)
    df_final[col] = np.clip(df_final[col], lower_limit, upper_limit)


# 7. Final Verification
print("\nPost-Cleaning Check:")
print(f"Any Nulls left in df_final? {df_final.isnull().values.any()}")
print(f"Final Cleaned Shape: {df_final.shape}")
print(df_final.head())
print(df_final.info())
print(df_final.describe())
print(df_final.isnull().sum())

# Convert to float32 (FINAL STEP)
for col in df_final.columns:
    df_final[col] = pd.to_numeric(df_final[col], downcast="float")

print(df_final.dtypes.value_counts())

# Save
df_final.to_csv('Cleaned_production_data.csv', index=False)
print("Saved successfully!")