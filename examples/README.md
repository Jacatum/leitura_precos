# Exemplos de Imagens para Teste

Este diretório contém exemplos de imagens para testar o sistema OCR.

## Como Usar

1. Coloque suas imagens de etiquetas neste diretório
2. Execute: `python advanced_ocr.py examples/sua_imagem.jpg`

## Formatos Suportados

- JPG/JPEG
- PNG  
- BMP
- WEBP

## Exemplos de Resultados

### Produto CAMIL Arroz 5kg
**Imagem:** etiqueta_camil.jpg
**Resultado:**
```
RS 12,49
RS 9,99
RS 59,94
```

### Informações Extras Detectadas
- Código de barras: 17896006711251
- Texto promocional: "LEVE + PAGUE -"
- Unidade: FD C/ 6,00 UN.

## Dicas para Melhores Resultados

1. **Boa iluminação** - Evite sombras
2. **Imagem nítida** - Sem blur
3. **Contraste alto** - Texto escuro, fundo claro
4. **Resolução adequada** - Mínimo 800x600px
5. **Ângulo reto** - Evite perspectiva
