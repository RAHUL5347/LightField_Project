import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import os
from tqdm import tqdm
from PIL import Image
import torchvision.transforms as T
import matplotlib.pyplot as plt


# --- 1. Custom Dataset Loader ---
class LightFieldDataset(Dataset):
    """
    Custom Dataset for loading light field data.
    Assumes structure:
    data_dir/
        scene1/
            view_00.png, view_01.png, ... view_80.png
            depth.png
        scene2/
            ...
    """
    def __init__(self, data_dir, use_random=True, transform=None):
        self.data_dir = data_dir
        self.scene_folders = os.listdir(data_dir)
        self.use_random = use_random
        self.transform = transform

    def __len__(self):
        return len(self.scene_folders)

    def __getitem__(self, idx):
        scene_path = os.path.join(self.data_dir, self.scene_folders[idx])

        if self.use_random:
            # --- Placeholder: Random tensors (for testing without dataset) ---
            light_field_stack = torch.randn(81, 3, 256, 256)   # [Views, C, H, W]
            ground_truth_depth = torch.randn(1, 256, 256)      # [1, H, W]
        else:
            # --- Load actual dataset (images must be available in folder) ---
            lf_views = []
            for v in range(81):  # assuming 9x9 grid = 81 views
                img_path = os.path.join(scene_path, f"view_{v:02d}.png")
                img = Image.open(img_path).convert("RGB")
                if self.transform:
                    img = self.transform(img)
                lf_views.append(img)

            light_field_stack = torch.stack(lf_views, dim=0)  # [Views, C, H, W]

            depth_path = os.path.join(scene_path, "depth.png")
            depth_img = Image.open(depth_path).convert("L")
            if self.transform:
                depth_img = self.transform(depth_img)
            ground_truth_depth = depth_img  # [1, H, W]

        return light_field_stack, ground_truth_depth


# --- 2. Neural Network Model ---
class LightFieldFeatureNet(nn.Module):
    def __init__(self):
        super(LightFieldFeatureNet, self).__init__()
        # CNN feature extractor for each view
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU()
        )
        # Depth predictor
        self.depth_predictor = nn.Sequential(
            nn.Conv2d(81 * 32, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 1, kernel_size=1)
        )

    def forward(self, lf_stack):
        # lf_stack: [B, Views, C, H, W]
        batch_size, num_views, channels, h, w = lf_stack.shape
        lf_stack = lf_stack.view(batch_size * num_views, channels, h, w)

        features = self.feature_extractor(lf_stack)

        _, feat_channels, feat_h, feat_w = features.shape
        features = features.view(batch_size, num_views * feat_channels, feat_h, feat_w)

        predicted_depth = self.depth_predictor(features)
        return predicted_depth


# --- 3. Training & Validation Functions ---
def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    loop = tqdm(dataloader, desc="Training", leave=False)
    for light_fields, ground_truth_depths in loop:
        light_fields = light_fields.to(device)
        ground_truth_depths = ground_truth_depths.to(device)

        optimizer.zero_grad()
        outputs = model(light_fields)
        loss = criterion(outputs, ground_truth_depths)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        loop.set_postfix(loss=loss.item())

    return running_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    if len(dataloader) == 0:
        return 0.0  # skip validation if dataloader is empty

    model.eval()
    running_loss = 0.0
    with torch.no_grad():
        loop = tqdm(dataloader, desc="Validation", leave=False)
        for light_fields, ground_truth_depths in loop:
            light_fields = light_fields.to(device)
            ground_truth_depths = ground_truth_depths.to(device)

            outputs = model(light_fields)
            loss = criterion(outputs, ground_truth_depths)
            running_loss += loss.item()

    return running_loss / len(dataloader)


# --- 4. Inference Function ---
def run_inference(model, dataset, device, save_path="predicted_depth.png"):
    model.eval()
    with torch.no_grad():
        lf_stack, _ = dataset[0]   # take first sample
        lf_stack = lf_stack.unsqueeze(0).to(device)  # add batch dimension
        prediction = model(lf_stack)
        prediction = prediction.squeeze().cpu().numpy()

        # Normalize for visualization
        prediction = (prediction - prediction.min()) / (prediction.max() - prediction.min() + 1e-8)

        # Save as image
        plt.imsave(save_path, prediction, cmap="viridis")
        print(f"✅ Inference done! Depth map saved at {save_path}")


# --- 5. Main Training Script ---
if __name__ == '__main__':
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Hyperparameters
    learning_rate = 0.001
    num_epochs = 3   # keep small for testing
    batch_size = 2
    val_split = 0.2

    # --- Dataset & Transforms ---
    os.makedirs("dummy_data/scene1", exist_ok=True)
    os.makedirs("dummy_data/scene2", exist_ok=True)
    os.makedirs("dummy_data/scene3", exist_ok=True)  # multiple scenes to avoid empty split

    transform = T.Compose([
        T.Resize((256, 256)),
        T.ToTensor()
    ])

    dataset = LightFieldDataset(data_dir="dummy_data", use_random=True, transform=transform)

    # --- Train/Validation split ---
    dataset_size = len(dataset)
    if dataset_size == 1:
        # If only one sample, skip validation
        train_dataset = dataset
        val_dataset = []
    else:
        val_size = max(1, int(val_split * dataset_size))
        train_size = max(1, dataset_size - val_size)
        # Ensure total matches dataset size
        if train_size + val_size > dataset_size:
            train_size = dataset_size - val_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False) if val_dataset else []

    # --- Model, Loss, Optimizer ---
    model = LightFieldFeatureNet().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # --- Training loop ---
    best_val_loss = float("inf")
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, val_loader, criterion, device) if val_loader else 0.0

        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_light_field_model.pth")
            print("✅ Best model saved!")

    print("Training finished.")

    # --- Run Inference after Training --
    print("Running inference on one sample...")
    model.load_state_dict(torch.load("best_light_field_model.pth", map_location=device))
    run_inference(model.to(device), dataset, device)
