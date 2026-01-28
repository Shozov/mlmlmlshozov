# Загрузка на GitHub

Репозиторий инициализирован, первый коммит создан.

## Что уже сделано
- `git init` — репозиторий создан
- `git add .` — файлы добавлены (исключены: parquet, _worker_*, standalone_optimizer/runs/optimizer_*)
- `git commit` — коммит: `Initial: crypto_ml_cursor_pack + standalone_optimizer`

## Что нужно сделать

### 1. Создать репозиторий на GitHub
- https://github.com/new
- Имя: `crypto_ml_cursor_pack` (или любое)
- Без README, .gitignore, license (всё уже в проекте)

### 2. Подключить remote и отправить код

Подставь вместо `ТВОЙ_USERNAME` и `ИМЯ_РЕПО` свои значения:

```powershell
cd C:\crypto_ml_cursor_pack

& "C:\Program Files\Git\bin\git.exe" remote add origin https://github.com/ТВОЙ_USERNAME/ИМЯ_РЕПО.git
& "C:\Program Files\Git\bin\git.exe" push -u origin main
```

Либо, если `git` уже в PATH:

```powershell
git remote add origin https://github.com/ТВОЙ_USERNAME/ИМЯ_РЕПО.git
git push -u origin main
```

### 3. Авторизация
При первом `git push` откроется окно входа (или запрос логина/пароля).  
Для HTTPS используй **Personal Access Token** вместо пароля:  
https://github.com/settings/tokens → Generate new token (classic), права `repo`.

---

После успешного `git push` этот файл можно удалить.
