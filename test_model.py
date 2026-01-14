import pickle
import numpy as np
import os

def test_prediction():
    print("Testing model loading...")
    if not os.path.exists('final_model.pkl'):
        print("Error: final_model.pkl not found")
        return
    if not os.path.exists('scaler.pkl'):
        print("Error: scaler.pkl not found")
        return

    with open('final_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print("Artifacts loaded successfully.")

    # Mock input: 3 bedrooms, 5.0 km, 2017, Brunswick (0,0), House (0,0)
    # Feature order from app.py: [bedrooms, distance_cbd, sale_year, suburb_Glen_Waverley, suburb_South_Yarra, property_type_t, property_type_u]
    mock_input = np.array([[3, 5.0, 2017, 0, 0, 0, 0]])
    
    print(f"Mock input shape: {mock_input.shape}")
    
    try:
        scaled_input = scaler.transform(mock_input)
        print("Scaling successful.")
        prediction = model.predict(scaled_input)
        print(f"Prediction successful: {prediction[0]}")
    except Exception as e:
        print(f"Error during prediction: {e}")

if __name__ == "__main__":
    test_prediction()
