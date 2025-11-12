import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock2D(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=False):
        super(ResBlock2D, self).__init__()
        self.stride = 2 if downsample else 1

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=self.stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.skip = nn.Sequential()
        if downsample or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=self.stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.skip(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)

'''
class Encoder(nn.Module):
    def __init__(self, z_dim):
        super(Encoder, self).__init__()
        self.conv1 = nn.Conv3d(1, 16, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv3d(16, 32, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv4 = nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1)
        self.conv5 = nn.Conv3d(128, 256, kernel_size=3, stride=2, padding=1)
        self.flatten = nn.Flatten()
        self.fc_mean = nn.Linear(256 * 4 * 4 * 2, z_dim)  # 调整线性层输入大小
        self.fc_log_var = nn.Linear(256 * 4 * 4 * 2, z_dim)
        self.z_dim = z_dim

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = F.relu(self.conv5(x))
        x = self.flatten(x)
        mean = self.fc_mean(x)
        log_var = self.fc_log_var(x)
        return mean, log_var
'''
class Encoder(nn.Module):
    def __init__(self, z_dim):
        super(Encoder, self).__init__()
        self.conv1 = nn.Conv3d(1, 16, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv3d(16, 32, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv4 = nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1)
        self.conv5 = nn.Conv3d(128, 256, kernel_size=3, stride=2, padding=1)
        
        # Apply Global Average Pooling (GAP) instead of flattening
        #self.gap = nn.AdaptiveAvgPool3d(1)  # This will reduce each channel to 1x1x1
        self.flatten = nn.Flatten()
        
        # Adjusting the input size for fc layers after GAP (output size is now 256)
        self.fc_mean = nn.Linear(256*5*2*7, z_dim)  # Now only 256, one per channel
        self.fc_log_var = nn.Linear(256*5*2*7, z_dim)
        self.z_dim = z_dim

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = F.relu(self.conv5(x))
        # Apply GAP (Global Average Pooling)
        #x = self.gap(x)
        # Flatten the output for the fully connected layers
        x = self.flatten(x)      
        mean = self.fc_mean(x)
        log_var = self.fc_log_var(x)
        
        return mean, log_var
    

class Encoder2D(nn.Module):
    def __init__(self, z_dim):
        super(Encoder2D, self).__init__()
        self.layer1 = ResBlock2D(1, 32, downsample=True)    # 150x200 → 75x100
        self.layer2 = ResBlock2D(32, 64, downsample=True)   # → 38x50
        self.layer3 = ResBlock2D(64, 128, downsample=True)  # → 19x25
        self.layer4 = ResBlock2D(128, 256, downsample=True) # → 10x13
        self.layer5 = ResBlock2D(256, 512, downsample=True) # → 5x7

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(512 * 5 * 7, 1024)
        self.fc2_mean = nn.Linear(1024, z_dim)
        self.fc2_log_var = nn.Linear(1024, z_dim)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        mean = self.fc2_mean(x)
        log_var = self.fc2_log_var(x)
        return mean, log_var

''' 
class Decoder(nn.Module):
    def __init__(self, z_dim):
        super(Decoder, self).__init__()
        self.fc = nn.Linear(z_dim, 256 * 4 * 4 * 2)
        self.conv_trans1 = nn.ConvTranspose3d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=(0,0,1))
        self.conv_trans2 = nn.ConvTranspose3d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=(0,0,1))
        self.conv_trans3 = nn.ConvTranspose3d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=(0,0,0))
        self.conv_trans4 = nn.ConvTranspose3d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=(1,1,1))
        self.conv_trans5 = nn.ConvTranspose3d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=(1,1,1))

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 256, 4, 4, 2)
        x = F.relu(self.conv_trans1(x))
        x = F.relu(self.conv_trans2(x))
        x = F.relu(self.conv_trans3(x))
        x = F.relu(self.conv_trans4(x))
        x = torch.sigmoid(self.conv_trans5(x))
        return x
'''   
class Decoder(nn.Module):
    def __init__(self, z_dim):
        super(Decoder, self).__init__()
        self.fc = nn.Linear(z_dim, 256 * 5 * 2 * 7)
        self.conv_trans1 = nn.ConvTranspose3d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=(1,1,0))
        self.conv_trans2 = nn.ConvTranspose3d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=(0,0,0))
        self.conv_trans3 = nn.ConvTranspose3d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=(1,0,1))
        self.conv_trans4 = nn.ConvTranspose3d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=(0,0,1))
        self.conv_trans5 = nn.ConvTranspose3d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=(1,1,1))

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 256, 5, 2, 7)  # Adjusted shape
        x = F.relu(self.conv_trans1(x))
        x = F.relu(self.conv_trans2(x))
        x = F.relu(self.conv_trans3(x))
        x = F.relu(self.conv_trans4(x))
        x = torch.sigmoid(self.conv_trans5(x))
        return x
    
class Decoder2D(nn.Module):
    def __init__(self, z_dim):
        super(Decoder2D, self).__init__()
        self.fc = nn.Linear(z_dim, 512 * 5 * 7)
        self.unflatten = nn.Unflatten(1, (512, 5, 7))

        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True)
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True)
        )
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True)
        )
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True)
        )
        self.up5 = nn.Sequential(
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.fc(x)
        x = self.unflatten(x)
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        x = self.up5(x)
        x = x[:, :, :150, :200]  # crop to match original
        return x

