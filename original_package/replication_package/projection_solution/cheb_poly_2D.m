function cheb_terms = cheb_poly_2D(X,min_x,max_x,Y,min_y,max_y, degree_x, degree_y)

    N = size(X,1);
    
    if N ~= size(Y,1) || size(X,2) > 1 || size(Y,2) > 1
       error('X and Y must be column vectors of the same length') 
    end    

    cheb_terms = zeros(N,(degree_x+1)*(degree_y+1));
    
    X_std = 2*(X-min_x) / (max_x-min_x) - 1;
    Y_std = 2*(Y-min_y) / (max_y-min_y) - 1;
    
    
    for j = 1:N     
         if abs(X_std(j)) < 1
             tmp1 = cos([0:degree_x]'*acos(X_std(j)));
         elseif X_std(j) >= 1
             tmp1 = cosh([0:degree_x]'*acosh(X_std(j)));
         else          
             tmp1 = (-1).^([0:degree_x]').*(cosh([0:degree_x]'*acosh(-X_std(j))));
         end      
         if abs(Y_std(j)) < 1
             tmp2 = cos([0:degree_y]'*acos(Y_std(j)));
         elseif Y_std(j) >= 1
             tmp2 = cosh([0:degree_y]'*acosh(Y_std(j)));
         else          
             tmp2 = (-1).^([0:degree_y]').*(cosh([0:degree_y]'*acosh(-Y_std(j))));
         end 
        
       cheb_terms(j,:) = vec(tmp1*tmp2')';
    end    

end

