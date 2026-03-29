from torchvision import transforms

# STL-10 normalization (computed from dataset)
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2471, 0.2435, 0.2616)


def get_weak_transform() -> transforms.Compose:
    """Weak augmentation for FixMatch pseudo-label generation."""
    return transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(96, padding=12),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def get_strong_transform() -> transforms.Compose:
    """Strong augmentation for FixMatch consistency training."""
    return transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(96, padding=12),
        transforms.TrivialAugmentWide(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def get_train_transform() -> transforms.Compose:
    """Standard training transform with moderate augmentation."""
    return transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(96, padding=12),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def get_test_transform() -> transforms.Compose:
    """Standard test transform."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
