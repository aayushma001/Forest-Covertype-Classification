from ModelTraining import load_feature_selected_data
features = load_feature_selected_data("train").drop(columns=["Cover_Type"]).columns.tolist()
print(features)
