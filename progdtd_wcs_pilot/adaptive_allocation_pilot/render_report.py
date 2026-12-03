"""Render the final narrative from completed CSV results without repeating inference."""
import csv
from pathlib import Path
import final_report
H=Path(__file__).resolve().parent
rows=[]
for row in csv.DictReader((H/'allocation_summary.csv').open()):
    typed={}
    for key,value in row.items():
        if key in ['split','match','method']:typed[key]=value
        elif not value:typed[key]=None
        elif key=='cap':typed[key]=int(value)
        else:typed[key]=float(value)
    rows.append(typed)
final_report.write_narrative(rows)
