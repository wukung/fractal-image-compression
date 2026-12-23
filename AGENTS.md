# Project Rules

- **每次修改後都要開啟一輪 code review**：完成程式碼修改並確認建置與測試通過後，必須啟動一輪 code review（例如使用 headless `claude -p --model claude-opus-5-5` 唯讀審查 `git diff` 與相關新檔案），整理出審查結果（依 Critical / Major / Minor / Nit 分級）回報給使用者，再決定是否繼續修正。
