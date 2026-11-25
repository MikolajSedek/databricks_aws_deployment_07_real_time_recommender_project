# Gemini WebUI 3×3 Catalog Grid Prompts (40 Grids → 360 SKUs)

Generate each square 1024×1024 image in your local Gemini WebUI subscription and save it to
`assets/raw_grids/<filename>`, then run `python scripts/slice_product_grids.py` to slice
all 360 `256×256` WebP thumbnails (~4–5 MB total).

## 01. `grid_01_women_boots_a.png` — Women_Footwear / Women_Boots (PRD-001..PRD-009)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Chestnut Italian Calfskin Chelsea Ankle Boots, (2) Apex Jet Black Italian Calfskin Chelsea Ankle Boots, (3) Apex Warm Taupe Italian Calfskin Chelsea Ankle Boots. Row 2: (4) Apex Chestnut Brushed Suede Knee-High Riding Boots, (5) Apex Jet Black Brushed Suede Knee-High Riding Boots, (6) Apex Warm Taupe Brushed Suede Knee-High Riding Boots. Row 3: (7) Apex Chestnut Pebbled Leather Block-Heel Booties, (8) Apex Jet Black Pebbled Leather Block-Heel Booties, (9) Apex Warm Taupe Pebbled Leather Block-Heel Booties. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 02. `grid_02_women_boots_b.png` — Women_Footwear / Women_Boots (PRD-010..PRD-018)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Chestnut Brushed Suede Chelsea Ankle Boots, (2) Studio Jet Black Brushed Suede Chelsea Ankle Boots, (3) Studio Warm Taupe Brushed Suede Chelsea Ankle Boots. Row 2: (4) Studio Chestnut Pebbled Leather Knee-High Riding Boots, (5) Studio Jet Black Pebbled Leather Knee-High Riding Boots, (6) Studio Warm Taupe Pebbled Leather Knee-High Riding Boots. Row 3: (7) Studio Chestnut Italian Calfskin Block-Heel Booties, (8) Studio Jet Black Italian Calfskin Block-Heel Booties, (9) Studio Warm Taupe Italian Calfskin Block-Heel Booties. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 03. `grid_03_women_heels_flats_a.png` — Women_Footwear / Women_Heels_Flats (PRD-019..PRD-027)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Nude Rose Nappa Leather Pointed-Toe Pumps, (2) Apex Midnight Black Nappa Leather Pointed-Toe Pumps, (3) Apex Burgundy Wine Nappa Leather Pointed-Toe Pumps. Row 2: (4) Apex Nude Rose Satin Trim Slingback Kitten Heels, (5) Apex Midnight Black Satin Trim Slingback Kitten Heels, (6) Apex Burgundy Wine Satin Trim Slingback Kitten Heels. Row 3: (7) Apex Nude Rose Patent Leather Ballet Loafers, (8) Apex Midnight Black Patent Leather Ballet Loafers, (9) Apex Burgundy Wine Patent Leather Ballet Loafers. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 04. `grid_04_women_heels_flats_b.png` — Women_Footwear / Women_Heels_Flats (PRD-028..PRD-036)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Nude Rose Satin Trim Pointed-Toe Pumps, (2) Studio Midnight Black Satin Trim Pointed-Toe Pumps, (3) Studio Burgundy Wine Satin Trim Pointed-Toe Pumps. Row 2: (4) Studio Nude Rose Patent Leather Slingback Kitten Heels, (5) Studio Midnight Black Patent Leather Slingback Kitten Heels, (6) Studio Burgundy Wine Patent Leather Slingback Kitten Heels. Row 3: (7) Studio Nude Rose Nappa Leather Ballet Loafers, (8) Studio Midnight Black Nappa Leather Ballet Loafers, (9) Studio Burgundy Wine Nappa Leather Ballet Loafers. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 05. `grid_05_women_tailored_trousers_a.png` — Women_Apparel / Women_Tailored_Trousers (PRD-037..PRD-045)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Charcoal Slate Merino Wool Blend High-Waist Wide-Leg Trousers, (2) Apex Oatmeal Sand Merino Wool Blend High-Waist Wide-Leg Trousers, (3) Apex Deep Navy Merino Wool Blend High-Waist Wide-Leg Trousers. Row 2: (4) Apex Charcoal Slate Stretch Crepe Pleated Cigarette Pants, (5) Apex Oatmeal Sand Stretch Crepe Pleated Cigarette Pants, (6) Apex Deep Navy Stretch Crepe Pleated Cigarette Pants. Row 3: (7) Apex Charcoal Slate Italian Twill Cropped Ankle Slacks, (8) Apex Oatmeal Sand Italian Twill Cropped Ankle Slacks, (9) Apex Deep Navy Italian Twill Cropped Ankle Slacks. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 06. `grid_06_women_tailored_trousers_b.png` — Women_Apparel / Women_Tailored_Trousers (PRD-046..PRD-054)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Charcoal Slate Stretch Crepe High-Waist Wide-Leg Trousers, (2) Studio Oatmeal Sand Stretch Crepe High-Waist Wide-Leg Trousers, (3) Studio Deep Navy Stretch Crepe High-Waist Wide-Leg Trousers. Row 2: (4) Studio Charcoal Slate Italian Twill Pleated Cigarette Pants, (5) Studio Oatmeal Sand Italian Twill Pleated Cigarette Pants, (6) Studio Deep Navy Italian Twill Pleated Cigarette Pants. Row 3: (7) Studio Charcoal Slate Merino Wool Blend Cropped Ankle Slacks, (8) Studio Oatmeal Sand Merino Wool Blend Cropped Ankle Slacks, (9) Studio Deep Navy Merino Wool Blend Cropped Ankle Slacks. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 07. `grid_07_women_blouses_tops_a.png` — Women_Apparel / Women_Blouses_Tops (PRD-055..PRD-063)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Ivory Pearl Mulberry Silk Silk Bow-Tie Blouse, (2) Apex Blush Petal Mulberry Silk Silk Bow-Tie Blouse, (3) Apex Emerald Silk Mulberry Silk Silk Bow-Tie Blouse. Row 2: (4) Apex Ivory Pearl Organic Cotton Poplin Draped Satin Shell, (5) Apex Blush Petal Organic Cotton Poplin Draped Satin Shell, (6) Apex Emerald Silk Organic Cotton Poplin Draped Satin Shell. Row 3: (7) Apex Ivory Pearl Fluid Viscose Tailored Poplin Shirt, (8) Apex Blush Petal Fluid Viscose Tailored Poplin Shirt, (9) Apex Emerald Silk Fluid Viscose Tailored Poplin Shirt. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 08. `grid_08_women_blouses_tops_b.png` — Women_Apparel / Women_Blouses_Tops (PRD-064..PRD-072)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Ivory Pearl Organic Cotton Poplin Silk Bow-Tie Blouse, (2) Studio Blush Petal Organic Cotton Poplin Silk Bow-Tie Blouse, (3) Studio Emerald Silk Organic Cotton Poplin Silk Bow-Tie Blouse. Row 2: (4) Studio Ivory Pearl Fluid Viscose Draped Satin Shell, (5) Studio Blush Petal Fluid Viscose Draped Satin Shell, (6) Studio Emerald Silk Fluid Viscose Draped Satin Shell. Row 3: (7) Studio Ivory Pearl Mulberry Silk Tailored Poplin Shirt, (8) Studio Blush Petal Mulberry Silk Tailored Poplin Shirt, (9) Studio Emerald Silk Mulberry Silk Tailored Poplin Shirt. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 09. `grid_09_women_dresses_a.png` — Women_Apparel / Women_Dresses (PRD-073..PRD-081)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Sapphire Blue Silk Georgette Belted Midi Wrap Dress, (2) Apex Forest Green Silk Georgette Belted Midi Wrap Dress, (3) Apex Classic Noir Silk Georgette Belted Midi Wrap Dress. Row 2: (4) Apex Sapphire Blue Ribbed Fine Knit A-Line Pleated Dress, (5) Apex Forest Green Ribbed Fine Knit A-Line Pleated Dress, (6) Apex Classic Noir Ribbed Fine Knit A-Line Pleated Dress. Row 3: (7) Apex Sapphire Blue Structured Ponte Structured Sheath Dress, (8) Apex Forest Green Structured Ponte Structured Sheath Dress, (9) Apex Classic Noir Structured Ponte Structured Sheath Dress. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 10. `grid_10_women_dresses_b.png` — Women_Apparel / Women_Dresses (PRD-082..PRD-090)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Sapphire Blue Ribbed Fine Knit Belted Midi Wrap Dress, (2) Studio Forest Green Ribbed Fine Knit Belted Midi Wrap Dress, (3) Studio Classic Noir Ribbed Fine Knit Belted Midi Wrap Dress. Row 2: (4) Studio Sapphire Blue Structured Ponte A-Line Pleated Dress, (5) Studio Forest Green Structured Ponte A-Line Pleated Dress, (6) Studio Classic Noir Structured Ponte A-Line Pleated Dress. Row 3: (7) Studio Sapphire Blue Silk Georgette Structured Sheath Dress, (8) Studio Forest Green Silk Georgette Structured Sheath Dress, (9) Studio Classic Noir Silk Georgette Structured Sheath Dress. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 11. `grid_11_men_dress_shoes_a.png` — Men_Footwear / Men_Dress_Shoes (PRD-091..PRD-099)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Cognac Tan Full-Grain Calfskin Cap-Toe Oxford Shoes, (2) Apex Espresso Brown Full-Grain Calfskin Cap-Toe Oxford Shoes, (3) Apex Obsidian Black Full-Grain Calfskin Cap-Toe Oxford Shoes. Row 2: (4) Apex Cognac Tan Burnished Leather Goodyear-Welted Derbies, (5) Apex Espresso Brown Burnished Leather Goodyear-Welted Derbies, (6) Apex Obsidian Black Burnished Leather Goodyear-Welted Derbies. Row 3: (7) Apex Cognac Tan Waxed Suede Penny Dress Loafers, (8) Apex Espresso Brown Waxed Suede Penny Dress Loafers, (9) Apex Obsidian Black Waxed Suede Penny Dress Loafers. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 12. `grid_12_men_dress_shoes_b.png` — Men_Footwear / Men_Dress_Shoes (PRD-100..PRD-108)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Cognac Tan Burnished Leather Cap-Toe Oxford Shoes, (2) Studio Espresso Brown Burnished Leather Cap-Toe Oxford Shoes, (3) Studio Obsidian Black Burnished Leather Cap-Toe Oxford Shoes. Row 2: (4) Studio Cognac Tan Waxed Suede Goodyear-Welted Derbies, (5) Studio Espresso Brown Waxed Suede Goodyear-Welted Derbies, (6) Studio Obsidian Black Waxed Suede Goodyear-Welted Derbies. Row 3: (7) Studio Cognac Tan Full-Grain Calfskin Penny Dress Loafers, (8) Studio Espresso Brown Full-Grain Calfskin Penny Dress Loafers, (9) Studio Obsidian Black Full-Grain Calfskin Penny Dress Loafers. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 13. `grid_13_men_sneakers_a.png` — Men_Footwear / Men_Sneakers (PRD-109..PRD-117)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Optic White Tumbled Leather Minimalist Court Sneakers, (2) Apex Slate Navy Tumbled Leather Minimalist Court Sneakers, (3) Apex Olive Stone Tumbled Leather Minimalist Court Sneakers. Row 2: (4) Apex Optic White Suede & Mesh Retro Suede Trainers, (5) Apex Slate Navy Suede & Mesh Retro Suede Trainers, (6) Apex Olive Stone Suede & Mesh Retro Suede Trainers. Row 3: (7) Apex Optic White Recycled Canvas Slip-On Knit Sneakers, (8) Apex Slate Navy Recycled Canvas Slip-On Knit Sneakers, (9) Apex Olive Stone Recycled Canvas Slip-On Knit Sneakers. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 14. `grid_14_men_sneakers_b.png` — Men_Footwear / Men_Sneakers (PRD-118..PRD-126)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Optic White Suede & Mesh Minimalist Court Sneakers, (2) Studio Slate Navy Suede & Mesh Minimalist Court Sneakers, (3) Studio Olive Stone Suede & Mesh Minimalist Court Sneakers. Row 2: (4) Studio Optic White Recycled Canvas Retro Suede Trainers, (5) Studio Slate Navy Recycled Canvas Retro Suede Trainers, (6) Studio Olive Stone Recycled Canvas Retro Suede Trainers. Row 3: (7) Studio Optic White Tumbled Leather Slip-On Knit Sneakers, (8) Studio Slate Navy Tumbled Leather Slip-On Knit Sneakers, (9) Studio Olive Stone Tumbled Leather Slip-On Knit Sneakers. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 15. `grid_15_men_chinos_trousers_a.png` — Men_Apparel / Men_Chinos_Trousers (PRD-127..PRD-135)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex British Khaki Brushed Cotton Twill Slim-Tapered Chinos, (2) Apex Deep Navy Brushed Cotton Twill Slim-Tapered Chinos, (3) Apex Stone Grey Brushed Cotton Twill Slim-Tapered Chinos. Row 2: (4) Apex British Khaki 4-Way Tech Stretch Stretch Travel Trousers, (5) Apex Deep Navy 4-Way Tech Stretch Stretch Travel Trousers, (6) Apex Stone Grey 4-Way Tech Stretch Stretch Travel Trousers. Row 3: (7) Apex British Khaki Organic Gabardine Pleated Twill Pants, (8) Apex Deep Navy Organic Gabardine Pleated Twill Pants, (9) Apex Stone Grey Organic Gabardine Pleated Twill Pants. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 16. `grid_16_men_chinos_trousers_b.png` — Men_Apparel / Men_Chinos_Trousers (PRD-136..PRD-144)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio British Khaki 4-Way Tech Stretch Slim-Tapered Chinos, (2) Studio Deep Navy 4-Way Tech Stretch Slim-Tapered Chinos, (3) Studio Stone Grey 4-Way Tech Stretch Slim-Tapered Chinos. Row 2: (4) Studio British Khaki Organic Gabardine Stretch Travel Trousers, (5) Studio Deep Navy Organic Gabardine Stretch Travel Trousers, (6) Studio Stone Grey Organic Gabardine Stretch Travel Trousers. Row 3: (7) Studio British Khaki Brushed Cotton Twill Pleated Twill Pants, (8) Studio Deep Navy Brushed Cotton Twill Pleated Twill Pants, (9) Studio Stone Grey Brushed Cotton Twill Pleated Twill Pants. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 17. `grid_17_men_denim_jeans_a.png` — Men_Apparel / Men_Denim_Jeans (PRD-145..PRD-153)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Raw Indigo Japanese Selvedge Athletic-Fit Tapered Jeans, (2) Apex Washed Charcoal Japanese Selvedge Athletic-Fit Tapered Jeans, (3) Apex Vintage Mid-Blue Japanese Selvedge Athletic-Fit Tapered Jeans. Row 2: (4) Apex Raw Indigo Organic Comfort Denim Straight Selvedge Denim, (5) Apex Washed Charcoal Organic Comfort Denim Straight Selvedge Denim, (6) Apex Vintage Mid-Blue Organic Comfort Denim Straight Selvedge Denim. Row 3: (7) Apex Raw Indigo Midweight Ring-Spun Denim Slim Stretch Jeans, (8) Apex Washed Charcoal Midweight Ring-Spun Denim Slim Stretch Jeans, (9) Apex Vintage Mid-Blue Midweight Ring-Spun Denim Slim Stretch Jeans. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 18. `grid_18_men_denim_jeans_b.png` — Men_Apparel / Men_Denim_Jeans (PRD-154..PRD-162)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Raw Indigo Organic Comfort Denim Athletic-Fit Tapered Jeans, (2) Studio Washed Charcoal Organic Comfort Denim Athletic-Fit Tapered Jeans, (3) Studio Vintage Mid-Blue Organic Comfort Denim Athletic-Fit Tapered Jeans. Row 2: (4) Studio Raw Indigo Midweight Ring-Spun Denim Straight Selvedge Denim, (5) Studio Washed Charcoal Midweight Ring-Spun Denim Straight Selvedge Denim, (6) Studio Vintage Mid-Blue Midweight Ring-Spun Denim Straight Selvedge Denim. Row 3: (7) Studio Raw Indigo Japanese Selvedge Slim Stretch Jeans, (8) Studio Washed Charcoal Japanese Selvedge Slim Stretch Jeans, (9) Studio Vintage Mid-Blue Japanese Selvedge Slim Stretch Jeans. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 19. `grid_19_men_casual_shirts_a.png` — Men_Apparel / Men_Casual_Shirts (PRD-163..PRD-171)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Sky Blue Heavyweight Oxford Cotton Oxford Button-Down Shirt, (2) Apex Crisp White Heavyweight Oxford Cotton Oxford Button-Down Shirt, (3) Apex Sage Moss Heavyweight Oxford Cotton Oxford Button-Down Shirt. Row 2: (4) Apex Sky Blue Belgian Linen Garment-Dyed Linen Shirt, (5) Apex Crisp White Belgian Linen Garment-Dyed Linen Shirt, (6) Apex Sage Moss Belgian Linen Garment-Dyed Linen Shirt. Row 3: (7) Apex Sky Blue Organic Cotton Flannel Brushed Flannel Overshirt, (8) Apex Crisp White Organic Cotton Flannel Brushed Flannel Overshirt, (9) Apex Sage Moss Organic Cotton Flannel Brushed Flannel Overshirt. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 20. `grid_20_men_casual_shirts_b.png` — Men_Apparel / Men_Casual_Shirts (PRD-172..PRD-180)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Sky Blue Belgian Linen Oxford Button-Down Shirt, (2) Studio Crisp White Belgian Linen Oxford Button-Down Shirt, (3) Studio Sage Moss Belgian Linen Oxford Button-Down Shirt. Row 2: (4) Studio Sky Blue Organic Cotton Flannel Garment-Dyed Linen Shirt, (5) Studio Crisp White Organic Cotton Flannel Garment-Dyed Linen Shirt, (6) Studio Sage Moss Organic Cotton Flannel Garment-Dyed Linen Shirt. Row 3: (7) Studio Sky Blue Heavyweight Oxford Cotton Brushed Flannel Overshirt, (8) Studio Crisp White Heavyweight Oxford Cotton Brushed Flannel Overshirt, (9) Studio Sage Moss Heavyweight Oxford Cotton Brushed Flannel Overshirt. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 21. `grid_21_toddler_rompers_a.png` — Kids_Baby / Toddler_Rompers (PRD-181..PRD-189)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Buttercup Yellow GOTS Organic Cotton Organic Footed Romper, (2) Apex Sky Mint GOTS Organic Cotton Organic Footed Romper, (3) Apex Soft Coral GOTS Organic Cotton Organic Footed Romper. Row 2: (4) Apex Buttercup Yellow Soft Bamboo Jersey Snap-Front Dungaree Jumpsuit, (5) Apex Sky Mint Soft Bamboo Jersey Snap-Front Dungaree Jumpsuit, (6) Apex Soft Coral Soft Bamboo Jersey Snap-Front Dungaree Jumpsuit. Row 3: (7) Apex Buttercup Yellow Brushed Interlock Knit Quilted Play Onesie, (8) Apex Sky Mint Brushed Interlock Knit Quilted Play Onesie, (9) Apex Soft Coral Brushed Interlock Knit Quilted Play Onesie. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 22. `grid_22_toddler_rompers_b.png` — Kids_Baby / Toddler_Rompers (PRD-190..PRD-198)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Buttercup Yellow Soft Bamboo Jersey Organic Footed Romper, (2) Studio Sky Mint Soft Bamboo Jersey Organic Footed Romper, (3) Studio Soft Coral Soft Bamboo Jersey Organic Footed Romper. Row 2: (4) Studio Buttercup Yellow Brushed Interlock Knit Snap-Front Dungaree Jumpsuit, (5) Studio Sky Mint Brushed Interlock Knit Snap-Front Dungaree Jumpsuit, (6) Studio Soft Coral Brushed Interlock Knit Snap-Front Dungaree Jumpsuit. Row 3: (7) Studio Buttercup Yellow GOTS Organic Cotton Quilted Play Onesie, (8) Studio Sky Mint GOTS Organic Cotton Quilted Play Onesie, (9) Studio Soft Coral GOTS Organic Cotton Quilted Play Onesie. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 23. `grid_23_kids_sneakers_a.png` — Kids_Baby / Kids_Sneakers (PRD-199..PRD-207)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Cobalt Blue Breathable Mesh Velcro Strap Sneakers, (2) Apex Berry Pink Breathable Mesh Velcro Strap Sneakers, (3) Apex Bright Tangerine Breathable Mesh Velcro Strap Sneakers. Row 2: (4) Apex Cobalt Blue Washable Canvas Cushioned Playground Runners, (5) Apex Berry Pink Washable Canvas Cushioned Playground Runners, (6) Apex Bright Tangerine Washable Canvas Cushioned Playground Runners. Row 3: (7) Apex Cobalt Blue Reinforced Toe Leather Slip-On Canvas Shoes, (8) Apex Berry Pink Reinforced Toe Leather Slip-On Canvas Shoes, (9) Apex Bright Tangerine Reinforced Toe Leather Slip-On Canvas Shoes. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 24. `grid_24_kids_sneakers_b.png` — Kids_Baby / Kids_Sneakers (PRD-208..PRD-216)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Cobalt Blue Washable Canvas Velcro Strap Sneakers, (2) Studio Berry Pink Washable Canvas Velcro Strap Sneakers, (3) Studio Bright Tangerine Washable Canvas Velcro Strap Sneakers. Row 2: (4) Studio Cobalt Blue Reinforced Toe Leather Cushioned Playground Runners, (5) Studio Berry Pink Reinforced Toe Leather Cushioned Playground Runners, (6) Studio Bright Tangerine Reinforced Toe Leather Cushioned Playground Runners. Row 3: (7) Studio Cobalt Blue Breathable Mesh Slip-On Canvas Shoes, (8) Studio Berry Pink Breathable Mesh Slip-On Canvas Shoes, (9) Studio Bright Tangerine Breathable Mesh Slip-On Canvas Shoes. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 25. `grid_25_kids_jackets_a.png` — Kids_Baby / Kids_Jackets (PRD-217..PRD-225)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Sunshine Yellow Recycled Ripstop Nylon Fleece-Lined Rain Parka, (2) Apex Ocean Teal Recycled Ripstop Nylon Fleece-Lined Rain Parka, (3) Apex Crimson Red Recycled Ripstop Nylon Fleece-Lined Rain Parka. Row 2: (4) Apex Sunshine Yellow Waterproof Shell Packable Puffer Jacket, (5) Apex Ocean Teal Waterproof Shell Packable Puffer Jacket, (6) Apex Crimson Red Waterproof Shell Packable Puffer Jacket. Row 3: (7) Apex Sunshine Yellow Plush Micro-Fleece Hooded Sherpa Zip Jacket, (8) Apex Ocean Teal Plush Micro-Fleece Hooded Sherpa Zip Jacket, (9) Apex Crimson Red Plush Micro-Fleece Hooded Sherpa Zip Jacket. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 26. `grid_26_kids_jackets_b.png` — Kids_Baby / Kids_Jackets (PRD-226..PRD-234)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Sunshine Yellow Waterproof Shell Fleece-Lined Rain Parka, (2) Studio Ocean Teal Waterproof Shell Fleece-Lined Rain Parka, (3) Studio Crimson Red Waterproof Shell Fleece-Lined Rain Parka. Row 2: (4) Studio Sunshine Yellow Plush Micro-Fleece Packable Puffer Jacket, (5) Studio Ocean Teal Plush Micro-Fleece Packable Puffer Jacket, (6) Studio Crimson Red Plush Micro-Fleece Packable Puffer Jacket. Row 3: (7) Studio Sunshine Yellow Recycled Ripstop Nylon Hooded Sherpa Zip Jacket, (8) Studio Ocean Teal Recycled Ripstop Nylon Hooded Sherpa Zip Jacket, (9) Studio Crimson Red Recycled Ripstop Nylon Hooded Sherpa Zip Jacket. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 27. `grid_27_kids_trousers_leggings_a.png` — Kids_Baby / Kids_Trousers_Leggings (PRD-235..PRD-243)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Heather Navy Organic French Terry Reinforced-Knee Joggers, (2) Apex Forest Pine Organic French Terry Reinforced-Knee Joggers, (3) Apex Berry Plum Organic French Terry Reinforced-Knee Joggers. Row 2: (4) Apex Heather Navy Stretch Cotton Jersey Stretch Jersey Leggings, (5) Apex Forest Pine Stretch Cotton Jersey Stretch Jersey Leggings, (6) Apex Berry Plum Stretch Cotton Jersey Stretch Jersey Leggings. Row 3: (7) Apex Heather Navy Soft Baby Corduroy Pull-On Corduroy Pants, (8) Apex Forest Pine Soft Baby Corduroy Pull-On Corduroy Pants, (9) Apex Berry Plum Soft Baby Corduroy Pull-On Corduroy Pants. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 28. `grid_28_kids_trousers_leggings_b.png` — Kids_Baby / Kids_Trousers_Leggings (PRD-244..PRD-252)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Heather Navy Stretch Cotton Jersey Reinforced-Knee Joggers, (2) Studio Forest Pine Stretch Cotton Jersey Reinforced-Knee Joggers, (3) Studio Berry Plum Stretch Cotton Jersey Reinforced-Knee Joggers. Row 2: (4) Studio Heather Navy Soft Baby Corduroy Stretch Jersey Leggings, (5) Studio Forest Pine Soft Baby Corduroy Stretch Jersey Leggings, (6) Studio Berry Plum Soft Baby Corduroy Stretch Jersey Leggings. Row 3: (7) Studio Heather Navy Organic French Terry Pull-On Corduroy Pants, (8) Studio Forest Pine Organic French Terry Pull-On Corduroy Pants, (9) Studio Berry Plum Organic French Terry Pull-On Corduroy Pants. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 29. `grid_29_teen_graphic_hoodies_a.png` — Youth_Streetwear / Teen_Graphic_Hoodies (PRD-253..PRD-261)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Washed Graphite 450gsm Heavy Fleece Oversized Boxy Hoodie, (2) Apex Electric Violet 450gsm Heavy Fleece Oversized Boxy Hoodie, (3) Apex Acid Lime 450gsm Heavy Fleece Oversized Boxy Hoodie. Row 2: (4) Apex Washed Graphite Acid-Wash French Terry Washed Heavyweight Pullover, (5) Apex Electric Violet Acid-Wash French Terry Washed Heavyweight Pullover, (6) Apex Acid Lime Acid-Wash French Terry Washed Heavyweight Pullover. Row 3: (7) Apex Washed Graphite Brushed Cotton Blend Zip-Up Street Hoodie, (8) Apex Electric Violet Brushed Cotton Blend Zip-Up Street Hoodie, (9) Apex Acid Lime Brushed Cotton Blend Zip-Up Street Hoodie. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 30. `grid_30_teen_graphic_hoodies_b.png` — Youth_Streetwear / Teen_Graphic_Hoodies (PRD-262..PRD-270)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Washed Graphite Acid-Wash French Terry Oversized Boxy Hoodie, (2) Studio Electric Violet Acid-Wash French Terry Oversized Boxy Hoodie, (3) Studio Acid Lime Acid-Wash French Terry Oversized Boxy Hoodie. Row 2: (4) Studio Washed Graphite Brushed Cotton Blend Washed Heavyweight Pullover, (5) Studio Electric Violet Brushed Cotton Blend Washed Heavyweight Pullover, (6) Studio Acid Lime Brushed Cotton Blend Washed Heavyweight Pullover. Row 3: (7) Studio Washed Graphite 450gsm Heavy Fleece Zip-Up Street Hoodie, (8) Studio Electric Violet 450gsm Heavy Fleece Zip-Up Street Hoodie, (9) Studio Acid Lime 450gsm Heavy Fleece Zip-Up Street Hoodie. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 31. `grid_31_teen_cargo_pants_a.png` — Youth_Streetwear / Teen_Cargo_Pants (PRD-271..PRD-279)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Cargo Olive Cotton Ripstop Parachute Wide Cargo Pants, (2) Apex Stealth Black Cotton Ripstop Parachute Wide Cargo Pants, (3) Apex Desert Sand Cotton Ripstop Parachute Wide Cargo Pants. Row 2: (4) Apex Cargo Olive Garment-Washed Twill Multi-Pocket Utility Cargos, (5) Apex Stealth Black Garment-Washed Twill Multi-Pocket Utility Cargos, (6) Apex Desert Sand Garment-Washed Twill Multi-Pocket Utility Cargos. Row 3: (7) Apex Cargo Olive Crinkle Tech Nylon Drawcord Ripstop Pants, (8) Apex Stealth Black Crinkle Tech Nylon Drawcord Ripstop Pants, (9) Apex Desert Sand Crinkle Tech Nylon Drawcord Ripstop Pants. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 32. `grid_32_teen_cargo_pants_b.png` — Youth_Streetwear / Teen_Cargo_Pants (PRD-280..PRD-288)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Cargo Olive Garment-Washed Twill Parachute Wide Cargo Pants, (2) Studio Stealth Black Garment-Washed Twill Parachute Wide Cargo Pants, (3) Studio Desert Sand Garment-Washed Twill Parachute Wide Cargo Pants. Row 2: (4) Studio Cargo Olive Crinkle Tech Nylon Multi-Pocket Utility Cargos, (5) Studio Stealth Black Crinkle Tech Nylon Multi-Pocket Utility Cargos, (6) Studio Desert Sand Crinkle Tech Nylon Multi-Pocket Utility Cargos. Row 3: (7) Studio Cargo Olive Cotton Ripstop Drawcord Ripstop Pants, (8) Studio Stealth Black Cotton Ripstop Drawcord Ripstop Pants, (9) Studio Desert Sand Cotton Ripstop Drawcord Ripstop Pants. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 33. `grid_33_skate_high_top_sneakers_a.png` — Youth_Streetwear / Skate_High_Top_Sneakers (PRD-289..PRD-297)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Checkerboard Black Abrasion-Resistant Suede Vulcanized Skate High-Tops, (2) Apex Crimson Flame Abrasion-Resistant Suede Vulcanized Skate High-Tops, (3) Apex Royal Cobalt Abrasion-Resistant Suede Vulcanized Skate High-Tops. Row 2: (4) Apex Checkerboard Black Heavy Duck Canvas Chunky Suede Mid-Tops, (5) Apex Crimson Flame Heavy Duck Canvas Chunky Suede Mid-Tops, (6) Apex Royal Cobalt Heavy Duck Canvas Chunky Suede Mid-Tops. Row 3: (7) Apex Checkerboard Black Full-Grain Leather Colorblock Court Highs, (8) Apex Crimson Flame Full-Grain Leather Colorblock Court Highs, (9) Apex Royal Cobalt Full-Grain Leather Colorblock Court Highs. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 34. `grid_34_skate_high_top_sneakers_b.png` — Youth_Streetwear / Skate_High_Top_Sneakers (PRD-298..PRD-306)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Checkerboard Black Heavy Duck Canvas Vulcanized Skate High-Tops, (2) Studio Crimson Flame Heavy Duck Canvas Vulcanized Skate High-Tops, (3) Studio Royal Cobalt Heavy Duck Canvas Vulcanized Skate High-Tops. Row 2: (4) Studio Checkerboard Black Full-Grain Leather Chunky Suede Mid-Tops, (5) Studio Crimson Flame Full-Grain Leather Chunky Suede Mid-Tops, (6) Studio Royal Cobalt Full-Grain Leather Chunky Suede Mid-Tops. Row 3: (7) Studio Checkerboard Black Abrasion-Resistant Suede Colorblock Court Highs, (8) Studio Crimson Flame Abrasion-Resistant Suede Colorblock Court Highs, (9) Studio Royal Cobalt Abrasion-Resistant Suede Colorblock Court Highs. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 35. `grid_35_running_shoes_a.png` — Activewear / Running_Shoes (PRD-307..PRD-315)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Neon Volt Engineered Knit Mesh Carbon-Plate Tempo Runners, (2) Apex Glacier Cyan Engineered Knit Mesh Carbon-Plate Tempo Runners, (3) Apex Solar Orange Engineered Knit Mesh Carbon-Plate Tempo Runners. Row 2: (4) Apex Neon Volt PEBA Foam Midsole Max-Cushion Road Trainers, (5) Apex Glacier Cyan PEBA Foam Midsole Max-Cushion Road Trainers, (6) Apex Solar Orange PEBA Foam Midsole Max-Cushion Road Trainers. Row 3: (7) Apex Neon Volt Ripstop Trail Mesh All-Terrain Trail Shoes, (8) Apex Glacier Cyan Ripstop Trail Mesh All-Terrain Trail Shoes, (9) Apex Solar Orange Ripstop Trail Mesh All-Terrain Trail Shoes. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 36. `grid_36_running_shoes_b.png` — Activewear / Running_Shoes (PRD-316..PRD-324)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Neon Volt PEBA Foam Midsole Carbon-Plate Tempo Runners, (2) Studio Glacier Cyan PEBA Foam Midsole Carbon-Plate Tempo Runners, (3) Studio Solar Orange PEBA Foam Midsole Carbon-Plate Tempo Runners. Row 2: (4) Studio Neon Volt Ripstop Trail Mesh Max-Cushion Road Trainers, (5) Studio Glacier Cyan Ripstop Trail Mesh Max-Cushion Road Trainers, (6) Studio Solar Orange Ripstop Trail Mesh Max-Cushion Road Trainers. Row 3: (7) Studio Neon Volt Engineered Knit Mesh All-Terrain Trail Shoes, (8) Studio Glacier Cyan Engineered Knit Mesh All-Terrain Trail Shoes, (9) Studio Solar Orange Engineered Knit Mesh All-Terrain Trail Shoes. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 37. `grid_37_performance_leggings_shorts_a.png` — Activewear / Performance_Leggings_Shorts (PRD-325..PRD-333)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Carbon Black Sweat-Wicking Nylon-Elastane High-Rise Pocket Leggings, (2) Apex Teal Surge Sweat-Wicking Nylon-Elastane High-Rise Pocket Leggings, (3) Apex Deep Berry Sweat-Wicking Nylon-Elastane High-Rise Pocket Leggings. Row 2: (4) Apex Carbon Black Recycled Aero-Mesh 2-in-1 Split Running Shorts, (5) Apex Teal Surge Recycled Aero-Mesh 2-in-1 Split Running Shorts, (6) Apex Deep Berry Recycled Aero-Mesh 2-in-1 Split Running Shorts. Row 3: (7) Apex Carbon Black Four-Way Compression Knit Seamless Training Tights, (8) Apex Teal Surge Four-Way Compression Knit Seamless Training Tights, (9) Apex Deep Berry Four-Way Compression Knit Seamless Training Tights. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 38. `grid_38_performance_leggings_shorts_b.png` — Activewear / Performance_Leggings_Shorts (PRD-334..PRD-342)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Carbon Black Recycled Aero-Mesh High-Rise Pocket Leggings, (2) Studio Teal Surge Recycled Aero-Mesh High-Rise Pocket Leggings, (3) Studio Deep Berry Recycled Aero-Mesh High-Rise Pocket Leggings. Row 2: (4) Studio Carbon Black Four-Way Compression Knit 2-in-1 Split Running Shorts, (5) Studio Teal Surge Four-Way Compression Knit 2-in-1 Split Running Shorts, (6) Studio Deep Berry Four-Way Compression Knit 2-in-1 Split Running Shorts. Row 3: (7) Studio Carbon Black Sweat-Wicking Nylon-Elastane Seamless Training Tights, (8) Studio Teal Surge Sweat-Wicking Nylon-Elastane Seamless Training Tights, (9) Studio Deep Berry Sweat-Wicking Nylon-Elastane Seamless Training Tights. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 39. `grid_39_athletic_compression_socks_a.png` — Activewear / Athletic_Compression_Socks (PRD-343..PRD-351)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Apex Graphite Grey Merino Performance Blend Arch-Support Quarter Socks, (2) Apex Pure White Merino Performance Blend Arch-Support Quarter Socks, (3) Apex Electric Coral Merino Performance Blend Arch-Support Quarter Socks. Row 2: (4) Apex Graphite Grey CoolMax Microfiber Graduated Calf Compression Socks, (5) Apex Pure White CoolMax Microfiber Graduated Calf Compression Socks, (6) Apex Electric Coral CoolMax Microfiber Graduated Calf Compression Socks. Row 3: (7) Apex Graphite Grey Anti-Blister Technical Yarn Cushioned No-Show Tabs, (8) Apex Pure White Anti-Blister Technical Yarn Cushioned No-Show Tabs, (9) Apex Electric Coral Anti-Blister Technical Yarn Cushioned No-Show Tabs. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```

## 40. `grid_40_athletic_compression_socks_b.png` — Activewear / Athletic_Compression_Socks (PRD-352..PRD-360)

```text
A clean 3x3 e-commerce catalog grid on a pure solid white (#FFFFFF) background with even spacing and no borders, no grid lines, and no text. Row 1: (1) Studio Graphite Grey CoolMax Microfiber Arch-Support Quarter Socks, (2) Studio Pure White CoolMax Microfiber Arch-Support Quarter Socks, (3) Studio Electric Coral CoolMax Microfiber Arch-Support Quarter Socks. Row 2: (4) Studio Graphite Grey Anti-Blister Technical Yarn Graduated Calf Compression Socks, (5) Studio Pure White Anti-Blister Technical Yarn Graduated Calf Compression Socks, (6) Studio Electric Coral Anti-Blister Technical Yarn Graduated Calf Compression Socks. Row 3: (7) Studio Graphite Grey Merino Performance Blend Cushioned No-Show Tabs, (8) Studio Pure White Merino Performance Blend Cushioned No-Show Tabs, (9) Studio Electric Coral Merino Performance Blend Cushioned No-Show Tabs. Studio product photography, crisp centered items, soft natural shadow strictly beneath each product.
```
