import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.conformance import conformance_checking

def compute_conformance(
    log_path,
    declare_model_path,
    output_path,
    output_name,
    dataset_info,
    *,
    filter_log_by,
    consider_vacuity,
):
    os.makedirs(output_path, exist_ok=True)

    conformance_checking_result = conformance_checking(
        log_path,
        declare_model_path,
        output_path=output_path,
        output_name=output_name,
        consider_vacuity=consider_vacuity,
        filter_log_by=filter_log_by,
        log_csv_separator=dataset_info.csv_separator,
        case_key=dataset_info.trace_key,
        activity_key=dataset_info.activity_key
    )
    conformance_checking_result.to_csv(os.path.join(output_path, f'conformance_checking_result_{output_name}.csv'))
    conformance_per_trace = conformance_checking_result.mean(axis=1)
    conformance_per_trace.to_csv(os.path.join(output_path, f'conformance_checking_per_trace_result_{output_name}.csv'))
    
    return conformance_per_trace.mean()