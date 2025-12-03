"""Simple audit logger utility"""
import json, time, os
LOG_FILE = 'logs/predictions_log.json'
def log(entry: dict):
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(json.dumps({ 'timestamp': time.time(), **entry }) + '\n')
