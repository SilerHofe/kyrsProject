import torch
from PIL import Image
import torchvision.transforms as transforms
import sys
sys.path.append('.')

from unet import UNet
from text_encoder import TextEncoder, SimpleTokenizer
from generator import Generator
from alpha_matting import alpha_matting
from stylegan2_full import StyleGAN2Generator
from mask_modifier import MaskModifier
from metrics import calculate_fid, calculate_is, calculate_ssim, plot_comparison

# Загрузка моделей (предполагаем обученные)
unet = UNet()
text_enc = TextEncoder()
gen = Generator()
stylegan2 = StyleGAN2Generator()
mask_mod = MaskModifier()

# Токенизатор
tokenizer = SimpleTokenizer()

# Функция полной генерации
def full_pipeline(original_image_path, text_description):
    # 1. Загрузить изображение
    image = Image.open(original_image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])
    img_tensor = transform(image).unsqueeze(0)

    # 2. Сегментация
    with torch.no_grad():
        mask = unet(img_tensor)  # (1, 19, 256, 256)

    # 3. Alpha matting для вырезания человека
    # Получить бинарную маску (предполагаем классы лица)
    person_mask = (mask[:, :10].sum(dim=1) > 0.5).float()  # Пример для классов лица
    cutout = alpha_matting(img_tensor.squeeze(0), person_mask.squeeze(0))

    # 4. Генерация произвольного человека (StyleGAN2)
    z = torch.randn(1, 512)
    random_person = stylegan2(z)

    # 5. Генерация новой сегментации по тексту
    tokens = tokenizer.encode(text_description).unsqueeze(0)
    text_vec = text_enc(tokens)
    new_mask = mask_mod(mask, text_vec)

    # 6. Генерация изображения по новой маске
    generated = gen(new_mask, text_vec)

    # Сохранить результаты
    to_pil = transforms.ToPILImage()
    gen_img = to_pil(generated.squeeze(0))
    gen_img.save('../result/generated.jpg')
    print("Generated image saved as ../result/generated.jpg")

    return img_tensor.squeeze(0), generated.squeeze(0), random_person.squeeze(0)

# Функция сравнения
def compare_methods(real_images, gen_images_list, method_names):
    fid_scores = []
    is_scores = []
    ssim_scores = []

    for gen_imgs in gen_images_list:
        fid = calculate_fid(real_images, gen_imgs)
        is_score = calculate_is(gen_imgs)
        ssim_score = calculate_ssim(real_images, gen_imgs)
        fid_scores.append(fid)
        is_scores.append(is_score)
        ssim_scores.append(ssim_score)

    plot_comparison(method_names, fid_scores, is_scores, ssim_scores)
    return fid_scores, is_scores, ssim_scores

# Пример использования
if __name__ == "__main__":
    # Обучить токенизатор
    sample_texts = ['сделать волосы длиннее', 'осветлить кожу', 'добавить очки']
    tokenizer.fit(sample_texts)

    # Полная пайплайн
    real, gen, random = full_pipeline('../demo_images/artur_standart.jpg', 'сделать волосы длиннее')

    # Сравнение (пример с фиктивными данными)
    real_list = [real] * 10
    gen_list1 = [gen] * 10
    gen_list2 = [random] * 10
    methods = ['Conditional Gen', 'Random Gen']
    compare_methods(real_list, [gen_list1, gen_list2], methods)