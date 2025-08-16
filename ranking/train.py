# ranking/train.py
import argparse, os, pickle, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

def fabricate_label(row):
    # Weak supervision using synthetic text + proxies
    score = 0
    desc = str(row.get('description','')).lower()
    ams = str(row.get('amenities','')).lower()
    price = float(row.get('price', 0))
    score += 1 if 'wifi' in ams or 'wifi' in desc else 0
    score += 1 if 'pool' in ams or 'pool' in desc else 0
    score += 0.5 if 'kitchen' in ams or 'kitchen' in desc else 0
    if 40 <= price <= 200:
        score += 0.5
    try:
        avail = float(row.get('availability_365', 0) or 0)
        if avail >= 100:
            score += 0.3
    except Exception:
        pass
    return 1 if score >= 1.5 else 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True, help='Path to listings CSV (Kaggle/InsideAirbnb)')
    ap.add_argument('--model_path', default='ranking/model.pkl')
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    for col in ['description','amenities','price','availability_365','room_type']:
        if col not in df.columns:
            df[col] = "" if col in ['description','amenities','room_type'] else 0

    X = pd.DataFrame()
    X['len_desc'] = df['description'].astype(str).str.len().fillna(0)
    ams = df['amenities'].astype(str).str.lower()
    X['has_wifi'] = ams.str.contains('wifi').astype(int)
    X['has_pool'] = ams.str_contains('pool', regex=False).astype(int) if hasattr(ams, "str") else 0
    X['has_kitchen'] = ams.str.contains('kitchen').astype(int)
    X['price'] = pd.to_numeric(df.get('price', 0), errors='coerce').fillna(0)
    X['availability'] = pd.to_numeric(df.get('availability_365', 0), errors='coerce').fillna(0)
    rt = df.get('room_type','').astype(str).str.lower()
    X['rt_entire'] = rt.str.contains('entire').astype(int)
    X['rt_private'] = rt.str.contains('private').astype(int)

    y = df.apply(fabricate_label, axis=1)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pipe = Pipeline([
        ('scaler', StandardScaler(with_mean=False)),
        ('clf', LogisticRegression(max_iter=1000))
    ])
    pipe.fit(Xtr, ytr)

    os.makedirs(os.path.dirname(args.model_path), exist_ok=True)
    with open(args.model_path, 'wb') as f:
        pickle.dump(pipe, f)

    acc = pipe.score(Xte, yte)
    print(f"Saved model to {args.model_path}. Test accuracy: {acc:.3f}")

if __name__ == '__main__':
    main()
