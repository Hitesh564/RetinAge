import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import RetinalDataset
from src.preprocessing import get_train_transforms, get_test_transforms
from src.model import build_model
from src.data_loader import prepare_data
from sklearn.metrics import mean_absolute_error 

def main():
    # =========================================
    # 1. DEVICE
    # =========================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)


    # =========================================
    # 2. LOAD DATA
    # =========================================
    csv_path = r"C:\Users\hites\Desktop\Retinal Age Gap\Data\ODIR-5K\data.xlsx"
    image_folder = r"C:\Users\hites\Desktop\Retinal Age Gap\Data\ODIR-5K\Training Images"

    train_df, val_df = prepare_data(csv_path, image_folder)
    train_df = train_df.sample(200)
    val_df = val_df.sample(50)

    train_dataset = RetinalDataset(train_df, transform=get_train_transforms())
    val_dataset = RetinalDataset(val_df, transform=get_test_transforms())

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)


    # =========================================
    # 3. MODEL
    # =========================================
    model = build_model()
    model = model.to(device)


    # =========================================
    # 4. LOSS & OPTIMIZER
    # =========================================
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    # =========================================
    # 5. TRAIN FUNCTION
    # =========================================
    def train_one_epoch(model, loader, optimizer, criterion):
        model.train()
        running_loss = 0.0

        for images, labels in tqdm(loader):
            images = images.to(device)
            labels = labels.to(device).float()

            optimizer.zero_grad()

            outputs = model(images).squeeze(1)

            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        return running_loss / len(loader)


    # =========================================
    # 6. VALIDATION FUNCTION
    # =========================================
    def validate(model, loader, criterion):
        model.eval()
        running_loss = 0.0

        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device)
                labels = labels.to(device).float()

                outputs = model(images).squeeze(1)

                loss = criterion(outputs, labels)
                running_loss += loss.item()

                # store for MAE
                all_preds.extend(outputs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

            # calculate MAE
            mae = mean_absolute_error(all_labels, all_preds)

            return running_loss / len(loader), mae


    # =========================================
    # 7. TRAIN LOOP
    # =========================================
    epochs = 1

    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_mae = validate(model, val_loader, criterion)

        print(f"Epoch {epoch+1}/{epochs}")
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val MAE: {val_mae:.2f}")


    # =========================================
    # 8. SAVE MODEL
    # =========================================
    torch.save(model.state_dict(), "model.pth")
    print("Model saved!")

if __name__ == "__main__":
    main()