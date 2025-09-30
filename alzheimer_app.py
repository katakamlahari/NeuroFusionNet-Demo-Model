# alzheimer_app_corrected.py
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import shap
import numpy as np
import pandas as pd

# -----------------------------
# 1. Clinical Feature Names
# -----------------------------
feature_names = [
    "Hippocampus Volume (MRI)",      
    "Entorhinal Cortex Thickness",   
    "Amyloid PET Uptake",             
    "Tau PET Uptake",                 
    "CSF Amyloid-beta",               
    "CSF Tau",                        
    "MMSE Score",                      
    "Age",                             
    "APOE4 Gene Presence",             
    "Blood Biomarker Level"            
]

# -----------------------------
# 2. Generate Dummy Dataset
# -----------------------------
@st.cache_data
def generate_dummy_data(n_samples=200, n_features=10):
    np.random.seed(42)
    X = np.random.rand(n_samples, n_features)
    y = np.random.randint(0, 2, n_samples)  # 0 = Normal, 1 = AD
    return train_test_split(X, y, test_size=0.2, random_state=42)

X_train, X_test, y_train, y_test = generate_dummy_data()

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# 3. VAE for Missing Data Imputation
# -----------------------------
class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim=5):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 32)
        self.fc_mu = nn.Linear(32, latent_dim)
        self.fc_logvar = nn.Linear(32, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, input_dim)

    def encode(self, x):
        h = F.relu(self.fc1(x))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.fc_decode(z), mu, logvar

vae = VAE(X_train.shape[1])
optimizer_vae = torch.optim.Adam(vae.parameters(), lr=1e-2)

def train_vae(X, epochs=10):
    vae.train()
    X_tensor = torch.tensor(X, dtype=torch.float32)
    for epoch in range(epochs):
        optimizer_vae.zero_grad()
        recon, mu, logvar = vae(X_tensor)
        loss = F.mse_loss(recon, X_tensor) + -0.5 * torch.sum(1 + logvar - mu**2 - logvar.exp())
        loss.backward()
        optimizer_vae.step()

train_vae(X_train)

X_train_imputed = vae(torch.tensor(X_train, dtype=torch.float32))[0].detach().numpy()
X_test_imputed = vae(torch.tensor(X_test, dtype=torch.float32))[0].detach().numpy()

# -----------------------------
# 4. MLP for Diagnosis Prediction
# -----------------------------
mlp = nn.Sequential(
    nn.Linear(X_train_imputed.shape[1], 16),
    nn.ReLU(),
    nn.Linear(16, 2),
    nn.LogSoftmax(dim=1)
)

optimizer_mlp = torch.optim.Adam(mlp.parameters(), lr=1e-2)
X_tensor = torch.tensor(X_train_imputed, dtype=torch.float32)
y_tensor = torch.tensor(y_train, dtype=torch.long)

for epoch in range(50):
    optimizer_mlp.zero_grad()
    out = mlp(X_tensor)
    loss = F.nll_loss(out, y_tensor)
    loss.backward()
    optimizer_mlp.step()

# -----------------------------
# 5. SHAP Explainability (Single Output)
# -----------------------------
def model_for_shap(x):
    """Return probability of AD (class 1)"""
    x_tensor = torch.tensor(x, dtype=torch.float32)
    with torch.no_grad():
        log_probs = mlp(x_tensor)
        probs = torch.exp(log_probs)
        return probs[:, 1].numpy()  # single scalar output per sample

explainer = shap.KernelExplainer(model_for_shap, X_train_imputed[:20])

# -----------------------------
# 6. Progression Modeling
# -----------------------------
progression_model = LinearRegression()
progression_model.fit(X_train_imputed, np.random.rand(len(X_train_imputed)))

# -----------------------------
# 7. Streamlit Web App
# -----------------------------
st.title("Alzheimer's Prediction Demo Model")
st.write("Enter patient clinical measurements:")

user_input = [st.number_input(f"{name}", 0.0, 1.0, 0.5) for name in feature_names]

if st.button("Predict"):
    user_tensor = torch.tensor([user_input], dtype=torch.float32)
    pred = mlp(user_tensor)
    diagnosis = torch.argmax(pred, dim=1).item()
    st.write(f"**Predicted Diagnosis:** {'AD (Alzheimer\'s Disease)' if diagnosis==1 else 'Normal'}")

    progression = progression_model.predict([user_input])[0]
    st.write(f"**Predicted Progression Score:** {progression:.2f}")

    st.write("**SHAP values for this patient:**")

    try:
        # Compute SHAP values for single output probability
        shap_values = explainer.shap_values(np.array([user_input]))
        shap_vals_sample = np.array(shap_values).flatten()  # 1D, length = num_features

        # Confirm lengths
        if len(shap_vals_sample) != len(feature_names):
            st.error(f"SHAP values length ({len(shap_vals_sample)}) does not match feature names ({len(feature_names)}).")
        else:
            shap_df = pd.DataFrame({
                "Feature": feature_names,
                "SHAP Value": shap_vals_sample
            }).sort_values(by="SHAP Value", key=abs, ascending=False)

            st.table(shap_df)
            st.bar_chart(shap_df.set_index("Feature")["SHAP Value"])
    except Exception as e:
        st.error(f"Error generating SHAP values: {e}")
