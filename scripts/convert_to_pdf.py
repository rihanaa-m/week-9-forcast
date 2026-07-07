from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.enums import TA_LEFT, TA_CENTER
import re
import os

# Read the markdown report
with open(r'c:\Users\hp\Desktop\weather app\INTERIM_REPORT.md', 'r', encoding='utf-8') as f:
    md_content = f.read()

# Create PDF
output_path = r'c:\Users\hp\Desktop\weather app\INTERIM_REPORT.pdf'
doc = SimpleDocTemplate(output_path, pagesize=A4, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=18)

# Create styles
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='CustomTitle', parent=styles['Heading1'], fontSize=18, textColor=colors.HexColor('#2c3e50'), spaceAfter=30))
styles.add(ParagraphStyle(name='CustomHeading2', parent=styles['Heading2'], fontSize=14, textColor=colors.HexColor('#34495e'), spaceAfter=12))
styles.add(ParagraphStyle(name='CustomHeading3', parent=styles['Heading3'], fontSize=12, textColor=colors.HexColor('#7f8c8d'), spaceAfter=10))
styles.add(ParagraphStyle(name='CustomBody', parent=styles['Normal'], fontSize=10, leading=14, spaceAfter=12))

# Parse markdown and convert to reportlab elements
story = []
lines = md_content.split('\n')

for line in lines:
    if line.startswith('# '):
        # Main title
        text = line[2:].strip()
        story.append(Paragraph(text, styles['CustomTitle']))
    elif line.startswith('## '):
        # Section heading
        text = line[3:].strip()
        story.append(Paragraph(text, styles['CustomHeading2']))
    elif line.startswith('### '):
        # Subsection heading
        text = line[4:].strip()
        story.append(Paragraph(text, styles['CustomHeading3']))
    elif line.startswith('- '):
        # Bullet point
        text = line[2:].strip()
        story.append(Paragraph(f'• {text}', styles['CustomBody']))
    elif line.startswith('1. ') or re.match(r'^\d+\. ', line):
        # Numbered list
        text = re.sub(r'^\d+\. ', '', line).strip()
        story.append(Paragraph(text, styles['CustomBody']))
    elif line.strip() == '':
        # Empty line - add spacer
        story.append(Spacer(1, 0.1*inch))
    elif line.startswith('```'):
        # Code block - skip
        continue
    elif '|' in line:
        # Table row - skip for simplicity
        continue
    else:
        # Regular paragraph - remove markdown formatting
        if line.strip():
            text = line.strip()
            # Remove markdown formatting
            text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)  # Bold
            text = re.sub(r'\*(.*?)\*', r'\1', text)  # Italic
            text = re.sub(r'`(.*?)`', r'\1', text)  # Code
            story.append(Paragraph(text, styles['CustomBody']))

# Build PDF
doc.build(story)

print(f"PDF report generated: {output_path}")
print(f"File size: {os.path.getsize(output_path) / 1024:.2f} KB")
