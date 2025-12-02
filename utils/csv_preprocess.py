"""
将csv中full_dialogue列的换行符从<==>替换为\n
"""

import csv
import os

input_file = 'data/postloan_initial_data_stage0.csv'
output_file = 'data/postloan_initial_data_stage1.csv'

# Try reading with utf-8 first, then gbk/gb18030 if it fails
encodings = ['utf-8', 'gbk', 'gb18030']

data = []
header = []
success = False
used_encoding = ''

for enc in encodings:
    try:
        print(f"Trying encoding: {enc}...")
        with open(input_file, 'r', encoding=enc, newline='') as f:
            reader = csv.reader(f)
            try:
                header = next(reader)
            except StopIteration:
                print("File is empty.")
                break
            
            # Find the index of 'full_dialogue'
            try:
                col_idx = header.index('full_dialogue')
            except ValueError:
                print(f"Column 'full_dialogue' not found with encoding {enc}")
                # If we can't find the header, maybe the encoding is wrong or the file structure is different
                continue
            
            for row in reader:
                if len(row) > col_idx:
                    row[col_idx] = row[col_idx].replace('<==>', '\n')
                data.append(row)
            
            success = True
            used_encoding = enc
            print(f"Successfully read with encoding: {enc}")
            break
    except UnicodeDecodeError:
        print(f"Encoding {enc} failed.")
        continue
    except Exception as e:
        print(f"Error with encoding {enc}: {e}")
        continue

if success:
    try:
        # Save with utf-8-sig for better compatibility with Excel on Windows
        with open(output_file, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(data)
        print(f"Successfully processed {len(data)} rows.")
        print(f"File saved to: {output_file}")
    except Exception as e:
        print(f"Error writing file: {e}")
else:
    print("Failed to read the file with tried encodings.")
