import os
from pathlib import Path

import pm4py
from Declare4Py.D4PyEventLog import D4PyEventLog
from Declare4Py.ProcessModels.DeclareModel import DeclareModel
from Declare4Py.ProcessMiningTasks.Discovery.DeclareMiner import DeclareMiner
from Declare4Py.ProcessMiningTasks.ConformanceChecking.MPDeclareAnalyzer import MPDeclareAnalyzer

from src.configs import GEN_ACTIVITY_KEY, GEN_TIMESTAMP_KEY, GEN_TRACE_KEY
from src.datasets.utils import read_log

#: Declare4Py only understands logs that follow the pm4py naming convention, so every
#: log is converted to it before being analysed.
LABEL_KEY = 'label'


def _convert_csv_log_to_xes(log_path, *, csv_separator, output_path, case_key, activity_key,
                            timestamp_key=GEN_TIMESTAMP_KEY, output_name='log.xes'):
    log = read_log(log_path, separator=csv_separator, verbose=False)
    converted_log_path = os.path.join(output_path, output_name)

    # Rename columns to standard names (necessary for Declare4Py)
    log.rename(columns={case_key: GEN_TRACE_KEY, activity_key: GEN_ACTIVITY_KEY, timestamp_key: GEN_TIMESTAMP_KEY}, inplace=True)

    # Ensure that the case id column is of type string (required by pm4py.write_xes)
    log[GEN_TRACE_KEY] = log[GEN_TRACE_KEY].astype(str)

    pm4py.write_xes(log, converted_log_path, case_id_key=GEN_TRACE_KEY)

    return converted_log_path


def _prepare_log_as_xes(log_path, *, output_path, output_name, filter_log_by, log_csv_separator,
                        case_key, activity_key, timestamp_key=GEN_TIMESTAMP_KEY):
    """Convert `log_path` to XES and/or filter it by label, ready for Declare4Py.

    Returns `(xes_path, is_temporary)`. `is_temporary` tells the caller whether
    `xes_path` was created here and should be removed once it's done with it.
    """
    log_path = Path(log_path)
    xes_path = None

    if log_path.suffix == '.csv':
        xes_path = _convert_csv_log_to_xes(
            log_path,
            csv_separator=log_csv_separator,
            output_path=output_path,
            case_key=case_key,
            activity_key=activity_key,
            timestamp_key=timestamp_key,
            output_name=f'{output_name}.xes',
        )

    if filter_log_by:
        if xes_path is not None:
            # Already converted above: filter the renamed log by label and re-convert.
            log_csv = read_log(xes_path, separator=log_csv_separator, verbose=False)
            log_csv = log_csv[log_csv[LABEL_KEY] == filter_log_by]
            filtered_csv_path = os.path.join(output_path, f'{output_name}_tmp.csv')
            log_csv.to_csv(filtered_csv_path, sep=log_csv_separator, index=False)
            xes_path = _convert_csv_log_to_xes(
                filtered_csv_path,
                csv_separator=log_csv_separator,
                output_path=output_path,
                case_key=case_key,
                activity_key=activity_key,
                timestamp_key=timestamp_key,
                output_name=f'{output_name}.xes',
            )
            os.remove(filtered_csv_path)
        else:
            # `log_path` was already XES: filter cases directly with pm4py.
            xes_log = pm4py.read_xes(str(log_path), return_legacy_log_object=True)
            filtered_xes_log = pm4py.filter_event_attribute_values(
                xes_log, attribute_key=LABEL_KEY, values=[filter_log_by], retain=True, level='case',
            )
            xes_path = os.path.join(output_path, f'{output_name}.xes')
            pm4py.write_xes(filtered_xes_log, file_path=xes_path)

    if xes_path is None:
        return str(log_path), False

    return xes_path, True


def discover_declare_model(log_path, *, log_csv_separator, case_key, activity_key, output_path,
                           consider_vacuity, min_support, itemsets_support, max_declare_cardinality,
                           filter_log_by, timestamp_key=GEN_TIMESTAMP_KEY):
    os.makedirs(output_path, exist_ok=True)

    xes_path, is_temporary = _prepare_log_as_xes(
        log_path,
        output_path=output_path,
        output_name='log',
        filter_log_by=filter_log_by,
        log_csv_separator=log_csv_separator,
        case_key=case_key,
        activity_key=activity_key,
        timestamp_key=timestamp_key,
    )

    event_log = D4PyEventLog(case_name=GEN_TRACE_KEY)
    event_log.parse_xes_log(log_path=xes_path)

    discovery = DeclareMiner(
        log=event_log,
        consider_vacuity=consider_vacuity,
        min_support=min_support,
        itemsets_support=itemsets_support,
        max_declare_cardinality=max_declare_cardinality
    )
    discovered_model = discovery.run()

    output_file = os.path.join(output_path, 'model.decl')
    discovered_model.to_file(output_file)

    # Temporary FIX: add a "|" at the end of each line of the file that contains a ","
    # This is necessary because d4py does not add a third "|" for binary constraints
    with open(output_file, 'r') as f:
        lines = f.readlines()
        for i, line in enumerate(lines):
            if ',' in line:
                lines[i] = line.strip() + ' |\n'

    with open(output_file, 'w') as f:
        f.writelines(lines)

    if is_temporary:
        os.remove(xes_path)

    return output_file


def conformance_checking(log_path, declare_model_path, *, output_path, output_name, consider_vacuity,
                         filter_log_by, log_csv_separator, case_key, activity_key,
                         timestamp_key=GEN_TIMESTAMP_KEY):
    os.makedirs(output_path, exist_ok=True)

    xes_path, is_temporary = _prepare_log_as_xes(
        log_path,
        output_path=output_path,
        output_name=output_name,
        filter_log_by=filter_log_by,
        log_csv_separator=log_csv_separator,
        case_key=case_key,
        activity_key=activity_key,
        timestamp_key=timestamp_key,
    )

    event_log = D4PyEventLog(case_name=GEN_TRACE_KEY)
    event_log.parse_xes_log(xes_path)

    declare_model = DeclareModel().parse_from_file(declare_model_path)

    basic_checker = MPDeclareAnalyzer(log=event_log, declare_model=declare_model, consider_vacuity=consider_vacuity)
    conf_check_res = basic_checker.run()

    if is_temporary:
        os.remove(xes_path)

    return conf_check_res.get_metric(metric='state')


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
