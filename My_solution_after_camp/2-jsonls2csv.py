import duckdb

query = """
COPY (
    SELECT
        * EXCLUDE (apps),
        CASE WHEN list_contains(apps, 'İzleGo') THEN 1 ELSE 0 END AS İzleGo,
        CASE WHEN list_contains(apps, 'RitimGo') THEN 1 ELSE 0 END AS RitimGo,
        CASE WHEN list_contains(apps, 'CüzdanX') THEN 1 ELSE 0 END AS CüzdanX,
        CASE WHEN list_contains(apps, 'HızlıPazar') THEN 1 ELSE 0 END AS HızlıPazar,
        CASE WHEN list_contains(apps, 'Konuşalım') THEN 1 ELSE 0 END AS Konuşalım
    FROM read_json('../Data/*.jsonl')
) TO '../Data/all_data.csv' (HEADER, DELIMITER ',')
"""
duckdb.execute(query)