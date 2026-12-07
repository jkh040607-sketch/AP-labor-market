function texify(filename,results_table)


rows = cell(size(results_table,1),1);
if strcmp(filename(end-3:end),'.tex')
    fid = fopen(filename, 'wt');
else    
    fid = fopen([filename,'.tex'], 'wt');
end

for k = 1:size(results_table,1)
    for r = 1:size(results_table,2)
        if r == 1
            rows{k,1} = results_table{k,r};
        else
            rows{k,1} = [rows{k,1},' & ',results_table{k,r}];
        end
    end
    rows{k,1} = [rows{k,1},' \\'];  

    %if k > 1
    fprintf(fid, '%s\n', rows{k,1});
    %end
end
char(rows);

fclose(fid);