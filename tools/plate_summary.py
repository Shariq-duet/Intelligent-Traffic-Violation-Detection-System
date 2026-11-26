import pandas as pd
df = pd.read_csv('output/license_plate_ocr_results.csv')
print('Total plates extracted:', len(df))
print('By category:')
print(df['category'].value_counts().to_string())
readable = df['is_readable'].sum()
print(f'\nReadable: {readable} ({readable/len(df)*100:.1f}%)')
hc = ((df['ocr_conf'] >= 0.75) & df['is_readable']).sum()
print(f'High confidence (>=75%): {hc}')
mask = df['is_readable'] == True
avg_conf = df.loc[mask, 'ocr_conf'].mean() * 100
print(f'Avg OCR conf (readable): {avg_conf:.1f}%')
