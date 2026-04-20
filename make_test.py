import csv
with open('public_train.csv', 'r') as f:
    reader = csv.DictReader(f)
    rows = list(reader)[:5]

with open('test_small.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['image_id','image_path'])
    writer.writeheader()
    writer.writerows(rows)

print('Created test_small.csv with', len(rows), 'images')
for r in rows:
    print('  ' + r['image_id'] + ': ' + r['image_path'])
