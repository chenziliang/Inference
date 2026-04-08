-- =============================================================================
-- Wildfire detection — Timeplus streams, Python UDF, and Materialized Views
--
-- Setup order:
--   1. SYSTEM INSTALL PYTHON PACKAGE 'requests'   (pre-installed, just in case)
--   2. Run this file top to bottom
--   3. Start serve.py before running any queries
-- =============================================================================


-- -----------------------------------------------------------------------------
-- 1. Source stream: ingested camera frames with metadata
-- -----------------------------------------------------------------------------
CREATE STREAM IF NOT EXISTS wildfire_frames
(
    camera_id   string,
    lat         float64,
    lon         float64,
    altitude_m  float32,
    frame_b64   string,         -- base64-encoded JPEG frame
    model_name  string          -- which model to use, e.g. 'clip', 'resnet50'
)
SETTINGS checkpoint_interval = 30;


-- -----------------------------------------------------------------------------
-- 2. Python UDF: calls FastAPI inference service and returns P(wildfire)
--
-- Args:
--   frame_b64  — base64-encoded JPEG frame
--   model_name — model to use ('clip', 'clip-large', 'resnet50', 'mobilenet')
--                loaded lazily on first use, cached in the service thereafter
--
-- Returns float32 probability in [0, 1]; -1.0 = decode error or unavailable.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION wildfire_score(frame_b64 string, model_name string)
RETURNS float32
LANGUAGE PYTHON AS $$
import requests

_ENDPOINT = "http://localhost:8000/infer"

# Reuse TCP connection across batches (module-level, initialised once)
_SESSION = requests.Session()
_SESSION.headers.update({"Content-Type": "application/json"})


def wildfire_score(frame_b64_list, model_name_list):
    results = [-1.0] * len(frame_b64_list)

    # Group frames by model so we make one HTTP call per distinct model
    # (avoids reloading the model mid-batch if all rows use the same model)
    groups: dict[str, list[int]] = {}
    for i, (b64, model) in enumerate(zip(frame_b64_list, model_name_list)):
        if not b64 or len(b64) <= 100:
            continue    # skip obviously invalid frames
        groups.setdefault(model or "clip", []).append(i)

    for model, indices in groups.items():
        try:
            resp = _SESSION.post(
                _ENDPOINT,
                json={
                    "frames": [frame_b64_list[i] for i in indices],
                    "model":  model,
                },
                timeout=10,
            )
            resp.raise_for_status()
            scores = resp.json()["scores"]

            for idx, score in zip(indices, scores):
                results[idx] = round(float(score), 4)

        except Exception:
            # Return sentinels for this group; MV filters with WHERE clause
            pass

    return results
$$;


-- -----------------------------------------------------------------------------
-- 3. Convenience wrapper — use a fixed default model (no model column needed)
-- -----------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION wildfire_score_clip(frame_b64 string)
RETURNS float32
LANGUAGE PYTHON AS $$
import requests

_ENDPOINT = "http://localhost:8000/infer"
_SESSION = requests.Session()
_SESSION.headers.update({"Content-Type": "application/json"})

def wildfire_score_clip(frame_b64_list):
    results = [-1.0] * len(frame_b64_list)
    valid = [(i, b64) for i, b64 in enumerate(frame_b64_list) if b64 and len(b64) > 100]
    if not valid:
        return results
    try:
        resp = _SESSION.post(
            _ENDPOINT,
            json={"frames": [b64 for _, b64 in valid], "model": "clip"},
            timeout=10,
        )
        resp.raise_for_status()
        for (i, _), score in zip(valid, resp.json()["scores"]):
            results[i] = round(float(score), 4)
    except Exception:
        pass
    return results
$$;


-- -----------------------------------------------------------------------------
-- 4. Materialized view: continuous per-frame inference
--    model_name column drives which model is used per row.
--    Use wildfire_score_clip() if your stream has no model_name column.
-- -----------------------------------------------------------------------------
CREATE MATERIALIZED VIEW IF NOT EXISTS wildfire_detections AS
SELECT
    camera_id,
    lat,
    lon,
    altitude_m,
    model_name,
    _tp_time                                            AS event_time,
    wildfire_score(frame_b64, model_name)               AS wildfire_prob
FROM wildfire_frames
WHERE wildfire_score(frame_b64, model_name) >= 0.5
EMIT PERIODIC 1s
SETTINGS checkpoint_interval = 30;


-- -----------------------------------------------------------------------------
-- 5. Materialized view: windowed confirmation (majority vote over 10 s)
-- -----------------------------------------------------------------------------
CREATE MATERIALIZED VIEW IF NOT EXISTS wildfire_alerts AS
SELECT
    camera_id,
    lat,
    lon,
    model_name,
    window_start,
    window_end,
    round(avg(wildfire_prob), 4)        AS avg_prob,
    count_if(wildfire_prob >= 0.7)      AS high_conf_frames,
    count()                             AS total_frames
FROM tumble(wildfire_detections, event_time, 10s)
GROUP BY camera_id, lat, lon, model_name, window_start, window_end
HAVING count_if(wildfire_prob >= 0.5) > count() * 0.6
EMIT AFTER WINDOW CLOSE
SETTINGS checkpoint_interval = 30;


-- -----------------------------------------------------------------------------
-- 6. Handy queries
-- -----------------------------------------------------------------------------

-- Ingest a test frame using clip:
--   INSERT INTO wildfire_frames (camera_id, lat, lon, altitude_m, frame_b64, model_name)
--   VALUES ('cam-001', 37.7749, -122.4194, 300.0, '<base64>', 'clip');

-- Ingest the same frame but use resnet50:
--   INSERT INTO wildfire_frames (camera_id, lat, lon, altitude_m, frame_b64, model_name)
--   VALUES ('cam-001', 37.7749, -122.4194, 300.0, '<base64>', 'resnet50');

-- Ad-hoc: score a frame with a specific model without an MV:
--   SELECT wildfire_score('<base64>', 'clip') AS prob;
--   SELECT wildfire_score('<base64>', 'mobilenet') AS prob;

-- Health check:
--   SELECT wildfire_score('', 'clip') AS sentinel;   -- should return -1.0

-- Check which models are loaded in the service:
--   curl http://localhost:8000/models

-- Pre-warm resnet50 (optional, avoids first-request latency):
--   curl -X POST http://localhost:8000/models/resnet50/load

-- Drop everything (reverse order):
--   DROP VIEW IF EXISTS wildfire_alerts;
--   DROP VIEW IF EXISTS wildfire_detections;
--   DROP FUNCTION IF EXISTS wildfire_score_clip;
--   DROP FUNCTION IF EXISTS wildfire_score;
--   DROP STREAM IF EXISTS wildfire_frames;
