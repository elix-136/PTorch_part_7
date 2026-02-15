from torchvision import datasets
import matplotlib.pyplot as plt

data_path = '../data-unversioned/p1ch7'
cifar10 = datasets.CIFAR10(data_path, train= True, download= True)
cifar10_val = datasets.CIFAR10(data_path, train=False, download=True)

class_names = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
img, label = cifar10[99]
img, label, class_names[label]

#plt.imshow(img)
#plt.show()

from torchvision import transforms

to_tensor = transforms.ToTensor()
img_t = to_tensor(img)
print(img_t.shape)