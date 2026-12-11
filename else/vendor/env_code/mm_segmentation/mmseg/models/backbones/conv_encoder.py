import torch.nn as nn
from mmseg.registry import MODELS

class conv_block(nn.Module):
    def __init__(self,ch_in,ch_out):
        super(conv_block,self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3,stride=1,padding=1,bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_out, ch_out, kernel_size=3,stride=1,padding=1,bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self,x):
        x = self.conv(x)
        return x

@MODELS.register_module()
class ConvEncoder(nn.Module):
    def __init__(self, input_ch=3, output_ch=128, output_size=(32,32)):
        super(ConvEncoder,self).__init__()
        self.Conv1 = conv_block(ch_in=input_ch,ch_out=int(output_ch/2))
        self.Conv2 = conv_block(ch_in=int(output_ch/2),ch_out=int(output_ch/2))
        self.Conv3 = conv_block(ch_in=int(output_ch/2),ch_out=output_ch)
        self.adaptive_avg_pool = nn.AdaptiveAvgPool2d(output_size)

    def forward(self,x):
        x1 = self.Conv1(x)
        x2 = self.Conv2(x1)
        x3 = self.Conv3(x2)
        x3 = self.adaptive_avg_pool(x3)
        return x3