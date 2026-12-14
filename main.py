import pandas as pd
import io
import pickle
import os

# Load the model globally so it only happens once
# We use the absolute path to ensure it finds the pkl file in the zip
current_dir = os.path.dirname(__file__)
model_path = os.path.join(current_dir, 'model.pkl')

with open(model_path, 'rb') as f:
    model = pickle.load(f)

def predict(match_data_str, ball_by_ball_str):
    """
    match_data_str: String format of the info CSV
    ball_by_ball_str: String format of the ball-by-ball CSV (first 3 overs)
    """
    
    # 1. Convert strings to DataFrames
    bbb_df = pd.read_csv(io.StringIO(ball_by_ball_str))
    
    # 2. Extract the same features you used during training
    # Calculate Total Runs
    bbb_df['total_runs'] = bbb_df['runs_off_bat'] + bbb_df['extras']
    
    # Feature 1: Runs at 3.0
    runs_at_3 = bbb_df['total_runs'].sum()
    
    # Feature 2: Wickets at 3.0
    wickets_at_3 = bbb_df['wicket_type'].notnull().sum()
    
    # Feature 3: Dots
    dots_at_3 = ((bbb_df['total_runs'] == 0) & (bbb_df['wides'].isnull())).sum()
    
    # Feature 4: Boundaries
    boundaries_at_3 = bbb_df['runs_off_bat'].isin([4, 6]).sum()
    
    # Feature 5: Last over runs (Over 2.x)
    last_over_runs = bbb_df[bbb_df['ball'] >= 2.0]['total_runs'].sum()
    
    # Feature 6: Innings (The prompt says only 1st innings data is provided)
    innings = 1 

    # 3. Create the feature vector for the model
    # Ensure the order of features matches your model.fit() order exactly!
    X_input = pd.DataFrame([[
        runs_at_3, 
        wickets_at_3, 
        dots_at_3, 
        boundaries_at_3, 
        last_over_runs, 
        innings
    ]])

    # 4. Make prediction
    prediction = model.predict(X_input)
    
    # Return as a float
    return float(prediction[0])