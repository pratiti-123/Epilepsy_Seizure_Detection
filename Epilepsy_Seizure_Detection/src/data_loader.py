# Data loading and preprocessing will be placed here

df = pd.read_csv('Epileptic Seizure Recognition.csv')
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
X = df.drop(columns=['y']).values
y = (df['y'].values == 1).astype(int)


RNG_SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RNG_SEED
)

