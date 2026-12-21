# AI Photo Denoise

Lokální AI odšumění fotek pro Linux, Windows a macOS (Apple Silicon), na vlastní grafice. Přetáhneš fotky nebo celé složky, appka je projede modelem a uloží do nové složky se stejnou strukturou. Nic se neposílá na internet.

[English](README.md) · **Čeština**

Appka umí česky, anglicky, francouzsky, rusky a ukrajinsky. Jazyk se vybírá při prvním spuštění a dá se změnit v nastavení.

![Hlavní okno: porovnání před/po, fronta fotek pod ním, nastavení v panelu vpravo](docs/screenshot-main.png)

<sub>Screenshoty: syntetická testovací tabulka se simulovaným šumem (ISO 12800), přegeneruješ je přes `tools/screenshots.py`.</sub>

## Co umí

- **JPG, PNG, HEIC, WebP, AVIF, TIFF i RAW** ze všech běžných foťáků (Sony ARW, Nikon NEF, Canon CR2/CR3, Fujifilm RAF, Olympus ORF, Panasonic RW2, Pentax PEF, DNG a další, cokoli přečte LibRaw). Každý soubor si zachová název, příponu i formát, včetně EXIF a barevného profilu; RAW se zpátky zapsat nedá, uloží se jako 16bit TIFF.
- **Dávky stovek fotek**: celé složky i s podsložkami, fronta s odhadem času, zastavení a pokračování kdykoli. Každé spuštění má vlastní složku se stejnou strukturou jako zdroj, originálů se nic nedotkne:

  ```
  Výlet/                     Obrázky/denoised/batch 2026-12-12 23-15/
  ├── den1/foto1.JPG    →    ├── den1/foto1.JPG
  ├── den2/foto2.ARW         ├── den2/foto2.tif
  └── foto3.JPG              └── foto3.JPG
  ```

  Po dokončení fronty otevře tlačítko *Otevřít složku* výsledek ve správci souborů.
- **Porovnání před/po** s posuvníkem, celoobrazovkový náhled se zoomem až na pixely.
- **Síla odšumění** 0–100 %: pod 100 % se vrátí část původního zrna, aby fotka nevypadala plasticky.
- **Tři režimy**: *Rychlý* (SCUNet), *Vyvážený* (průměr SCUNet a Nagi, měřeně nejlepší) a *Nejvyšší kvalita* (navíc průměr ze 4 převrácených kopií fotky). Bez vah Nagi zbude Rychlý a Nejvyšší kvalita.
- **Výběr modelu** s poznámkou, na co se hodí. Další modely přidáš vložením souboru do `models/`.
- **Přesnost a velikost dlaždice** s odhadem času a paměti grafiky přímo v aplikaci. Když paměť nestačí, appka sama zmenší dlaždici.
- Světlý i tmavý režim, nativní okno (GTK4 + WebKitGTK) spouštěné z plochy.

| | |
|---|---|
| ![Celoobrazovkové porovnání se zoomem](docs/screenshot-viewer.png) | ![Světlý režim, panel vlevo](docs/screenshot-light.png) |

## Rychlost

Jedna fotka 24 MP (velikost Sony a6400), RTX 3080 10 GB, dávka přes aplikaci včetně načtení a uložení. JPG s dlaždicí 2048 px, RAW/TIFF s 1024 px:

| Režim | JPG (fp16) | RAW/TIFF (fp32) | 400 fotek JPG |
|---|---|---|---|
| Rychlý (SCUNet) | 3,8 s | ~9 s | ~25 min |
| Vyvážený (SCUNet + Nagi) | 5,6 s | ~19 s | ~38 min |
| Nejvyšší kvalita | ~19 s | ~75 s | ~2 h |

RAW navíc potřebuje vyvolání (rawpy), to v tabulce není. Co zrychlilo:
- `torch.compile` (SCUNet 5,9 → 3,6 s, Nagi na grafice 7,5 → 2 s).
- Všechny dlaždice mají stejnou velikost, takže zkompilovaný model vidí jeden tvar.
- Dvě fotky se zpracovávají souběžně: načítání a ukládání jedné běží, zatímco grafika počítá druhou.

Grafika s 6 GB paměti zvládne menší dlaždice (768–1024 px), jen o něco pomaleji. Když paměť dojde, appka dlaždici sama zmenší.

## Kvalita

Kolik šumu ubylo oproti zašuměné fotce; v závorce PSNR v dB (víc = blíž čisté fotce). Měřeno stejnou cestou jako appka (`tools/kvalita.py`):

| | PolyU (100 výřezů) | Nam (25 výřezů) | a6400, ISO 16000 |
|---|---|---|---|
| bez odšumění | 0 % (35,97) | 0 % (37,06) | 0 % (27,71) |
| SCUNet | 21 % (38,03) | 47 % (42,50) | 42 % (32,50) |
| Nagi | 36 % (39,81) | 30 % (40,20) | 26 % (30,33) |
| **SCUNet + Nagi (70/30)** | **31 % (39,19)** | **51 % (43,19)** | **46 % (33,00)** |

- **PolyU** a **Nam** jsou páry zašuměná/čistá fotka ze skutečných foťáků. Nagi byl na PolyU trénovaný, proto tam vychází nejlíp.
- **a6400 ISO 16000** jsou dva snímky ze stativu. Čistou fotku nemáme, chyba se odhaduje z rozdílu dvou šumů (Noise2Noise).
- Průměr dvou různých modelů potlačí chyby každého z nich.
- Průměrování převrácených kopií (režim Nejvyšší kvalita) přidá jen ~0,05 dB. fp32 proti fp16 nepřidá nic měřitelného.

### Všechny vyzkoušené modely

15 modelů na stejných datech (prosinec 2026). Čas = jedna fotka 24 MP na RTX 3080 bez `torch.compile`; appka model kompiluje a je až 4× rychlejší.

| Model | PolyU | Nam | a6400, ISO 16000 | Čas |
|---|---|---|---|---|
| **SCUNet + Nagi (70/30)** | **31 % (39,19)** | **51 % (43,19)** | **46 % (33,00)** | 22 s |
| SCUNet | 21 % (38,03) | 47 % (42,50) | 42 % (32,50) | 6 s |
| SCUNet GAN | 12 % (37,09) | 32 % (40,38) | 41 % (32,27) | 6 s |
| MIRNet v2 | 15 % (37,39) | 25 % (39,57) | 34 % (31,34) | 35 s |
| NAFNet-32 (SIDD) | 13 % (37,13) | 28 % (39,88) | 33 % (31,15) | 4 s |
| Uformer-16 (SIDD) | 17 % (37,61) | 31 % (40,29) | 27 % (30,47) | 4 s |
| MPRNet (SIDD) | 16 % (37,47) | 27 % (39,76) | 27 % (30,47) | 21 s |
| Nagi | 36 % (39,81) | 30 % (40,20) | 26 % (30,33) | 15 s |
| Uformer-B (SIDD) | 16 % (37,44) | 27 % (39,77) | 25 % (30,18) | 9 s |
| Restormer | 17 % (37,63) | 32 % (40,43) | 22 % (29,86) | 28 s |
| RealPLKSR DeNoise | hůř (29,78) | hůř (30,22) | 27 % (30,39) | 21 s |
| NIND UtNet | 0 % (36,01) | 13 % (38,28) | 2 % (27,91) | 2 s |
| PromptIR | hůř (29,96) | hůř (31,27) | hůř (27,24) | 24 s |
| NAFNet-64 (SIDD) | 1 % (36,04) | 21 % (39,09) | ve fp16 se rozbije | 9 s |
| DRUNet | 5 % (36,39) | 10 % (37,98) | — | — |
| RAM | 7 % (36,61) | 14 % (38,34) | — | — |

- Žádný nepřekoná SCUNet + Nagi. Modely trénované na šum z mobilů (SIDD: NAFNet, Uformer, MPRNet) nebo na umělý šum (DRUNet, RAM, PromptIR) jsou na fotkách z foťáku horší; PromptIR a RealPLKSR vyšly dokonce hůř než neupravená fotka.
- Třetí model ve směsi (Uformer, MPRNet, NAFNet, SCUNet GAN, NIND) přidá nanejvýš 0,15 dB (asi 1 %), nestojí to za čas navíc.
- SCUNet + NAFNet-32 by byla nejlepší dvojice na fotce z a6400 (48 %), ale NAFNet ve fp16 přetéká: verze se šířkou 64 zničí celé plochy fotky. Proto se nepoužívá.
- DRUNet a RAM potřebují na vstupu sílu šumu; odhadla se z každé fotky a doladila na nejlepší výsledek.

## Instalace

| | Grafika | Poznámka |
|---|---|---|
| **Linux** (Arch, CachyOS, Ubuntu, Debian, Fedora, openSUSE, …) | NVIDIA GeForce řada RTX 20 nebo novější, ovladač 580+ | vyzkoušeno na CachyOS + RTX 3080 |
| **Windows 10/11** | totéž | zkušebně, zatím nevyzkoušené |
| **macOS 12.3+** | Apple Silicon (M1 a novější) | zkušebně, zatím nevyzkoušené; pomalejší než NVIDIA, Intel Macy ne |

Aspoň 4 GB paměti grafiky. Bez použitelné grafiky appka pojede na procesoru, ale minuty na fotku; v nastavení to napíše.

### Stažení

| | Soubor | Jak spustit |
|---|---|---|
| **Linux** | [AppImage](https://github.com/Deb-git15/photo-denoise/releases/latest/download/AI-Photo-Denoise-linux-x86_64.AppImage) | Povol spouštění (`chmod +x`) a dvakrát klikni. Zkopíruje se do `~/.local/share/ai-photo-denoise` a přidá se do nabídky. |
| **Windows** | [ZIP](https://github.com/Deb-git15/photo-denoise/releases/latest/download/AI-Photo-Denoise-windows-x64.zip) | Rozbal celou složku a dvakrát klikni na *AI Photo Denoise*. SmartScreen může varovat: Další informace, Přesto spustit. |
| **macOS** | [ZIP](https://github.com/Deb-git15/photo-denoise/releases/latest/download/AI-Photo-Denoise-macos-arm64.zip) | Rozbal a otevři. Appka není podepsaná: jednou ji povol v Nastavení systému, Soukromí a zabezpečení. |

SCUNet a uv jsou uvnitř. Při prvním spuštění se jednou stáhne Python a knihovny pro grafiku: pár minut, několik GB, asi 15 GB volného místa. Váhy Nagi v balíčku kvůli licenci nejsou, takže máš režimy *Rychlý* a *Nejvyšší kvalita*; pro *Vyvážený* viz [Nagi](#nagi-denoise-volitelně). Kontrolní součty jsou v `SHA256SUMS.txt` u vydání. Soubory sestavuje `tools/release.py`.

Postup níže je instalace ze zdrojového kódu.

### Linux

Potřebuješ [uv](https://docs.astral.sh/uv/getting-started/installation/) (stáhne Python a knihovny sám, poprvé to trvá pár minut) a pro nativní okno GTK4 + WebKitGTK 6 a PyGObject. Bez nich se appka otevře v prohlížeči.

| Distribuce | Balíčky pro okno (volitelné) |
|---|---|
| Arch / CachyOS / Manjaro | `sudo pacman -S webkitgtk-6.0 python-gobject zenity` |
| Ubuntu 24.04+ / Debian 13+ | `sudo apt install gir1.2-webkit-6.0 python3-gi zenity` |
| Fedora | `sudo dnf install webkitgtk6.0 python3-gobject zenity` |

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/Deb-git15/photo-denoise.git
cd photo-denoise
./install.sh
```

`install.sh` stáhne model SCUNet (72 MB) do `models/` a přidá Denoise do nabídky aplikací a na plochu. Ovladač NVIDIA zkontroluješ příkazem `nvidia-smi`: musí ukázat verzi 580 nebo novější (CUDA 13).

### macOS (zkušebně, zatím nevyzkoušené)

Apple Silicon (M1 a novější), macOS 12.3 a novější:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/Deb-git15/photo-denoise.git
cd photo-denoise
./install.sh
```

`install.sh` dá `AI Photo Denoise.app` do `~/Applications`. Appka se otevře v prohlížeči; malé okno s tlačítkem *Stop* ji vypne. Grafika se používá přes Metal (MPS), bez `torch.compile`, takže je to pomalejší než na NVIDIA.

### Windows (zkušebně, zatím nevyzkoušené)

Potřebuješ Windows 10/11, NVIDIA grafiku s aktuálním ovladačem (CUDA 13), [Git](https://git-scm.com/download/win) a [uv](https://docs.astral.sh/uv/getting-started/installation/):

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
git clone https://github.com/Deb-git15/photo-denoise.git
cd photo-denoise
powershell -ExecutionPolicy Bypass -File install.ps1
```

`install.ps1` stáhne model a dá na plochu zástupce AI Photo Denoise. Ten spustí `AI Photo Denoise.bat`, který otevře appku v prohlížeči; zavřením jeho okna konzole appku vypneš. Na Windows se torch bere z indexu PyTorch s CUDA a `torch.compile` používá [triton-windows](https://github.com/woct0rdho/triton-windows). Když kompilace selže, appka jede dál bez ní, asi o 40 % pomaleji.

Pro příkazovou řádku na Windows použij stejné volby jako `AI Photo Denoise.bat`, jinak uv nainstaluje torch jen pro procesor:

```powershell
uv run --python 3.12 --index https://download.pytorch.org/whl/cu132 --with "triton-windows>=3.9,<3.10" denoise.py C:\Fotky\vecer -o C:\Fotky\vecer-dn
```

## Spuštění

- **Z nabídky / plochy**: ikona AI Photo Denoise.
- **V prohlížeči**: `uv run gui.py` (otevře http://127.0.0.1:8765; když ten port drží jiný program, další volný až po 8774, nebo nastav `DENOISE_PORT`).
- **Z příkazové řádky**, bez okna:

```bash
uv run denoise.py ~/Obrázky/vecer -o ~/Obrázky/denoised --mix 0.9
```

  Výsledky jdou do `~/Obrázky/denoised/batch <datum čas>/` se stejnými podsložkami jako `vecer/`. Volby: `--preset fast|balanced|best` (jakýkoli režim z `models.json`), `--model models/…` (i `a.pth+b.pt` = směs), `--tta 1|2|4`, `--mix 0..1` (síla), `--prec auto|fp16|fp32`, `--tile 1536`, `--quality 95`.

Server poslouchá jen na `127.0.0.1` a přijímá požadavky jen z vlastní stránky.

## Nastavení

Boční panel shora dolů:

| Volba | Co dělá |
|---|---|
| Režim | *Rychlý*, *Vyvážený* a *Nejvyšší kvalita* vyberou model a průměrování převrácených fotek za tebe. *Vlastní*: model a přesnost si zvolíš sám. |
| Síla odšumění | Míchá výsledek s originálem. Čas na ní nezávisí. |
| Model | Viz níže. |
| Přesnost výpočtu | *Automaticky*: JPG v fp16 (rozdíl proti fp32 je pod 0,2 úrovně z 255, v JPG neviditelný), RAW a TIFF v fp32, protože se dál upravují a tlačí stíny. |
| Velikost dlaždice | Fotka se počítá po kusech, aby se vešla do paměti grafiky. Větší = rychlejší, ale víc VRAM. Pod volbou je, kolik paměti grafiky potřebuje z toho, co má tvoje karta. |

**Nastavení** (ozubené kolo dole v panelu): jazyk (English, Français, Čeština, Русский, Українська), výstupní složka (*Vybrat…* otevře systémové okno pro výběr složky) a log. Vedle něj se panel přesouvá doleva nebo doprava a appka přepíná tmavý a světlý režim. Při prvním spuštění se appka zeptá na jazyk a stranu panelu.

## Když se něco pokazí

V Nastavení je cesta k logu a systém, na kterém appka běží; **Ukázat** otevře jeho složku. Ten soubor pošli s popisem chyby: je v něm systém, grafika, chyby a názvy souborů, žádné fotky.

| Systém | Log |
|---|---|
| Linux | `~/.cache/denoise/denoise.log` |
| macOS | `~/Library/Logs/Denoise/denoise.log` |
| Windows | `%LOCALAPPDATA%\Denoise\denoise.log` |

## Modely

| Model | Na co | Licence vah |
|---|---|---|
| **SCUNet** (`scunet_color_real_psnr.pth`) | Výchozí. Spolehlivý, věrný, nic si nevymýšlí, rychlý. Trénovaný na realistický šum. | Apache-2.0 ([cszn/SCUNet](https://github.com/cszn/SCUNet), soubor z [cszn/KAIR](https://github.com/cszn/KAIR/releases), MIT) |
| **Nagi Denoise V2-L** (volitelný) | Trénovaný na skutečný šum z fotoaparátů, ve strukturách nechá víc detailu. Pomalejší. | **CC BY-NC 4.0, jen nekomerčně** |

### Nagi Denoise (volitelně)

Kód knihovny [nagi_denoise](https://github.com/uniuyuni/nagi_denoise) je pod Apache-2.0 a appka ho umí použít. **Váhy modelu tady nejsou**: mají licenci CC BY-NC 4.0 (jen nekomerční použití), protože jsou natrénované i na datasetu PolyU s nekomerční licencí. Kdo je chce, stáhne si je sám:

```bash
curl -L -o models/nagi_v2_l_ft2_final.pt \
  https://huggingface.co/uniuyuni/nagi_denoise/resolve/2a13afef7de960c4b38b3a9d70e25a7396ef3429/nagi_v2_l_ft2_final.pt
```

Stažením přijímáš podmínky [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): výsledky ani model nepoužívej komerčně. Autor: uniuyuni.

## Pro profesionály: modely, režimy a ladění

Všechno, co appka nabízí, je v jednom souboru [`models.json`](models.json); kód se měnit nemusí. Po úpravě appku restartuj.

```json
{
  "presets": [
    {"id": "fast", "model": "scunet_color_real_psnr.pth", "tta": 1,
     "title": {"en": "Fast", "cs": "Rychlý"}, "note": {"cs": "Jen SCUNet."}},
    {"id": "best", "model": "scunet_color_real_psnr.pth+nagi_v2_l_ft2_final.pt", "fallback": "scunet_color_real_psnr.pth", "tta": 4}
  ],
  "models": {
    "scunet_color_real_psnr.pth+nagi_v2_l_ft2_final.pt": {"weight": 0.7, "title": "SCUNet + Nagi"},
    "NAFNet-SIDD-width64.pth": {"title": "NAFNet", "note": {"cs": "Trénovaný na šum z mobilů (SIDD)."}}
  }
}
```

- **presets** jsou režimy v nabídce *Režim* a pro `--preset`, v tomto pořadí. `tta` = průměr z 1, 2 nebo 4 převrácených kopií. Režim, jehož soubory chybí, použije `fallback`, nebo se skryje.
- **models** přidají souboru v `models/` název a popis (text jako jeden řetězec, nebo po jazycích: `en`, `fr`, `cs`, `ru`, `uk`; záloha je angličtina). Název `a+b` je **směs** dvou souborů; `weight` je podíl `a` (0–1, výchozí 0,7).
- Proměnné prostředí: `DENOISE_COMPILE=0` vypne `torch.compile`, `TORCHINDUCTOR_CACHE_DIR` přesune mezipaměť zkompilovaných jader (výchozí `~/.cache/denoise/inductor`).

### Jak přidat další model

1. **Soubor s vahami** (`.pth`, `.pt` nebo `.safetensors`) dej do `models/`. Po restartu appky se objeví v nabídce; záznam v `models.json` je volitelný.
2. Funguje každý model, který umí načíst [spandrel](https://github.com/chaiNNer-org/spandrel#model-architecture-support) a který bere **barevnou fotku v sRGB 0–1 a vrací stejně velkou**: např. SCUNet, NAFNet, KBNet, Uformer, SwinIR (seznam závisí na verzi spandrel). Pozor na modely trénované jen na umělý (gaussovský) šum: na fotky z fotoaparátu bývají horší.
3. Aby z něj byl režim, přidej ho do `presets` v `models.json`.

4. **Model s jiným vstupem** (lineární světlo, mapa síly šumu, vlastní knihovna) potřebuje obal. Vzorem je třída `Nagi` v [`denoise.py`](denoise.py):
   - `infer(x, half, tile)` dostane tensor 1×3×H×W (sRGB 0–1, na CPU) a vrátí stejný.
   - Volitelné `finish(y)` dostane výsledek jako `numpy` H×W×3 a běží na CPU mimo zámek grafiky.
   
   Obal pak zapoj v `load_model()` podle jména souboru.
5. **Změř kvalitu**: `uv run tools/kvalita.py --pairs slozka/ MODEL…` (páry `*_real`/`*_mean` nebo `*_noise`/`*_gt`), nebo `--n2n A.JPG B.JPG MODEL…` pro dva snímky ze stativu. **Změř rychlost**: `uv run tools/compare.py vysledky foto1.jpg foto2.jpg` projede fotky všemi modely v `models/` a zapíše časy do `vysledky/log.txt`. `uv run tools/dlazdice.py MODEL 1536 foto.jpg ref/` změří čas a VRAM pro jednu velikost dlaždice. Odhady v nastavení jsou v tabulce `EST` v [`index.html`](index.html).

## Struktura

| Soubor | |
|---|---|
| `denoise.py` | Jádro: načtení fotek a RAW, dlaždice, modely, uložení. Funguje i samostatně z příkazové řádky. |
| `gui.py` | Lokální server (jen standardní knihovna Pythonu). |
| `index.html` | Celé uživatelské rozhraní včetně překladů, bez závislostí. |
| `models.json` | Modely, směsi a režimy s texty v 5 jazycích. |
| `window.py`, `denoise-app.sh` | Nativní okno (Linux) a spouštěč (Linux, macOS). |
| `install.sh` | Stažení modelu, položka v nabídce (Linux) nebo `AI Photo Denoise.app` (macOS). |
| `install.ps1`, `AI Photo Denoise.bat` | Totéž pro Windows. |
| `test_denoise.py` | Samotest bez GPU: `uv run test_denoise.py`. |
| `tools/` | Měření (rychlost podle síly, porovnání modelů, dlaždice, šum) a `screenshots.py`, který nafotí obrázky do `docs/`. |

## Omezení

- Model se poprvé pro každou velikost dlaždice a přesnost kompiluje (`torch.compile`), trvá to 2–10 minut. Pak je v `~/.cache/denoise/inductor` a start trvá jen ~15 s. Vypnutí: `DENOISE_COMPILE=0`, pak je výpočet asi o 40 % pomalejší.

- NVIDIA potřebuje GeForce řady RTX 20 nebo novější (CUDA 13 starší karty vypustila). Na Macu jen Apple Silicon. Na procesoru trvá jedna fotka minuty.
- RAW se vyvolá jednoduše (vyvážení bílé z fotoaparátu, bez automatického zesvětlení), takže výsledek bývá tmavší. Do 16bit TIFF se nezapisuje EXIF.
- Podpora Windows a macOS je nová a nevyzkoušená.

## Licence

Kód: [MIT](LICENSE). Váhy modelů nejsou součástí repozitáře a mají vlastní licence (viz [Modely](#modely)). Knihovny: PyTorch (BSD), spandrel (MIT), rawpy (MIT), tifffile (BSD), Pillow (MIT-CMU), nagi_denoise (Apache-2.0).
