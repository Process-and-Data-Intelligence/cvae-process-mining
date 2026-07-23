def add_trace_attribute_relative_timestamp_to_first_activity(
    log, *, trace_key, timestamp_key, custom_timestamp_key):

    traces = list(log.groupby(trace_key).groups.values())
    log[custom_timestamp_key] = 0.0

    # get ts of first activity in the log
    lowest_timestamp = log[timestamp_key].min()

    for t in traces:
        # get ts of first activity in trace
        lowest_timestamp_trace = log.iloc[t][timestamp_key].min()
        # compute diff between first activity in trace and first activity in log
        custom_timestamp = (lowest_timestamp_trace - lowest_timestamp).total_seconds() / 60.0

        log.loc[t, custom_timestamp_key] = custom_timestamp

    return log


def add_relative_timestamp_between_activities(
    log, *, trace_key, timestamp_key, custom_timestamp_key):

    traces = list(log.groupby(trace_key).groups.values())
    log[custom_timestamp_key] = 0.0

    for t in traces:
        for n, a in enumerate(t):
            if n == 0:
                log.loc[a, custom_timestamp_key] = 0.0
                continue

            log.loc[a, custom_timestamp_key] = (log.iloc[t[n]][timestamp_key] - log.iloc[t[n-1]][timestamp_key]).total_seconds() / 60.0

    return log
