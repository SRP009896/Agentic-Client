import json

with open('../sft_train_data.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

print("--- Parsed Content of First Sample ---")
content = data[0]['conversations'][2]['value']
print(content)
print("\n--- Check for Double Escaping ---")
if '\\"' in content:
    print("WARNING: Found literal backslash-quote sequence in parsed string. Double escaping detected!")
else:
    print("SUCCESS: No double escaping found. The backslashes in the file are just standard JSON syntax.")
