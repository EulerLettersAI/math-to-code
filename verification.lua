-- Show the Verification status in the title block of every lesson notebook
-- (.ipynb and .Rmd files under lessons/), but not on overview (index) pages.
-- The status itself comes from `verified: true` in the notebook's front matter.

function Meta(meta)
  local input = (quarto and quarto.doc and quarto.doc.input_file) or ""
  input = input:gsub("\\", "/")
  local name = input:match("([^/]+)$") or ""
  local in_lessons = input:find("/lessons/", 1, true) ~= nil
  local is_notebook = name:match("%.ipynb$") or name:match("%.[Rr]md$")
  local is_index = name:match("^index%.") ~= nil
  if in_lessons and is_notebook and not is_index then
    meta["show-verification"] = true
  end
  return meta
end
