# download from remote repository to local directory of main branch
# pull from remote repository to keep local directory updated
# by default, the name of main branch is `main`

# sed -i 's/\r$//' git_script/git_fetch_pull.sh

git fetch

git checkout main

git pull origin main