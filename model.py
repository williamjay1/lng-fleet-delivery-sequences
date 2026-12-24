"""Read and write CSV tables for panel.py."""
import csv
def write(name,rows):
    with open(name+'.csv','w',encoding='utf8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
def read(fn):
    with open(fn,encoding='utf8') as f:return list(csv.DictReader(f))
