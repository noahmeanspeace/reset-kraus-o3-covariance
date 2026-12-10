from gks2_o3.src.finite_beta_hunt import iter_finite_search
from scripts.storage import write_json


def alarm_sink(events, events_path, alarms, alarms_path, save_state):
    def store(event):
        def upsert(items):
            for i, old in enumerate(items):
                if old["alarm_id"] == event["alarm_id"]:
                    items[i] = event
                    return
            items.append(event)

        upsert(events)
        write_json(events_path, events)
        if event["status"] == "confirmed" and event["confirmed"]:
            upsert(alarms)
            write_json(alarms_path, alarms)
        save_state()
    return store


def finish_finite(finite, finite_path, events, events_path, alarms, alarms_path, save_state):
    store = alarm_sink(events, events_path, alarms, alarms_path, save_state)
    seen = [r["case_id"] for r in finite]
    for row in iter_finite_search(skip_case_ids=seen, nodes=12, max_evals=64, on_alarm=store):
        finite.append(row)
        write_json(finite_path, finite)
        save_state()
