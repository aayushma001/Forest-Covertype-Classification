import great_expectations as gx
import pandas as pd


def run_covtype_ge_validation(
    covtype_csv_path: str = "/home/covertype/Covertype/airflow/dags/Dataset/covtype.csv",
):
    """
    Validate the Covertype dataset with Great Expectations.
    """
    df = pd.read_csv(covtype_csv_path, header=0)
    context = gx.get_context()
    if "default_pandas_datasource" not in [ds["name"] for ds in context.list_datasources()]:
        context.add_datasource(
            name="default_pandas_datasource",
            class_name="Datasource",
            execution_engine={"class_name": "PandasExecutionEngine"},
            data_connectors={
                "default_runtime_data_connector_name": {
                    "class_name": "RuntimeDataConnector",
                    "batch_identifiers": ["default_identifier_name"],
                }
            },
        )
    print(f"Context type: {type(context).__name__}")
    suite_name = "covtype_expectation_suite"
    context.add_or_update_expectation_suite(expectation_suite_name=suite_name)
    batch_request = gx.core.batch.RuntimeBatchRequest(
        datasource_name="default_pandas_datasource",
        data_connector_name="default_runtime_data_connector_name",
        data_asset_name="covtype_data",
        runtime_parameters={"batch_data": df},
        batch_identifiers={"default_identifier_name": "default_identifier"},
    )
    validator = context.get_validator(
        batch_request=batch_request,
        expectation_suite_name=suite_name,
    )

    # === Expectations ===
    # Basic table-level expectations
    validator.expect_table_row_count_to_be_between(min_value=1)
    validator.expect_table_column_count_to_equal(55)

    # Target column
    validator.expect_column_values_to_not_be_null("Cover_Type")
    validator.expect_column_values_to_be_in_set("Cover_Type", value_set=[1, 2, 3, 4, 5, 6, 7])

    # Continuous columns
    continuous_columns = [
        "Elevation",
        "Aspect",
        "Slope",
        "Horizontal_Distance_To_Hydrology",
        "Vertical_Distance_To_Hydrology",
        "Horizontal_Distance_To_Roadways",
        "Hillshade_9am",
        "Hillshade_Noon",
        "Hillshade_3pm",
        "Horizontal_Distance_To_Fire_Points",
    ]
    for col in continuous_columns:
        if col == "Vertical_Distance_To_Hydrology":
            validator.expect_column_values_to_be_between(column=col, min_value=-9999)  
        else:
            validator.expect_column_values_to_be_between(column=col, min_value=0)

    # Binary wilderness & soil type columns
    binary_columns = [c for c in df.columns if "Wilderness_Area" in c or "Soil_Type" in c]
    for col in binary_columns:
        validator.expect_column_values_to_be_in_set(column=col, value_set=[0, 1])

    # Save suite
    validator.save_expectation_suite(discard_failed_expectations=False)

    # === Validate ===
    validation_result = validator.validate()

    print("Validation success:", validation_result.success)
    print("Validation statistics:", validation_result.statistics)
    print("\nDetailed Expectation Results:\n")

    for idx, result in enumerate(validation_result.results, 1):
        expectation_type = result.expectation_config.expectation_type
        kwargs = result.expectation_config.kwargs
        success = result.success
        print(f"Expectation {idx}: {expectation_type}")
        print(f"Kwargs: {kwargs}")
        print(f"Success: {success}")

        if not success:
            unexpected = result.result.get("unexpected_list", None)
            if unexpected:
                print(f"Unexpected values: {unexpected}")
            elif "unexpected_percent" in result.result:
                print(f"Unexpected %: {result.result['unexpected_percent']:.2f}%")
            elif "element_count" in result.result:
                print(f"Details: {result.result}")

        print("-" * 80)

    if not validation_result.success:
        raise ValueError("Great Expectations validation failed!")

    return {
        "success": validation_result.success,
        "statistics": validation_result.statistics,
    }
